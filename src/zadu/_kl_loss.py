"""SNE (Hinton and Roweis 2002) and fixed-scale t-SNE (van der Maaten and Hinton 2008)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .engine.resources import CONDITIONAL_PROBABILITIES

if TYPE_CHECKING:
    import torch


class _Target(NamedTuple):
    p: torch.Tensor
    log_p: torch.Tensor
    pairs: torch.Tensor | None


def _target(runner, emb):
    import torch

    cached = getattr(runner, "_kl_target", None)
    if cached is not None and (cached.p.device, cached.p.dtype) == (
        emb.device,
        emb.dtype,
    ):
        return cached

    # Reuse the exact input entropy fits, including ties and geodesic inputs.
    plan = runner._execution_plan.metric_plans[0]
    request = next(
        b.requests[0]
        for b in plan.bindings
        if b.requirement == CONDITIONAL_PROBABILITIES
    )
    conditional = runner._resource_cache.get(request)
    n = len(conditional)
    joint = runner._metrics[0].params["method"] == "tsne"
    if joint:
        # Pool both directions of P and Q. Their factors of two cancel in P/Q.
        masses = np.empty(n * (n - 1) // 2, dtype=conditional.dtype)
        pos = 0
        for i in range(n - 1):
            end = pos + n - i - 1
            masses[pos:end] = (conditional[i, i + 1 :] + conditional[i + 1 :, i]) / n
            pos = end
    else:
        # Keep the full directed distribution for each anchor in SNE.
        masses = conditional
    with torch.inference_mode(False), torch.no_grad():
        # Joint masses are privately owned. Directed masses may alias the
        # evaluation cache, so keep its immutability boundary explicit.
        make = torch.as_tensor if joint else torch.tensor
        p = make(masses, dtype=emb.dtype, device=emb.device)
        del masses
        log_p = p.log()
        log_p.masked_fill_(p == 0, 0.0)
        pairs = (
            torch.triu_indices(n, n, 1, device=emb.device)
            if joint and emb.device.type not in ("cpu", "mps")
            else None
        )
        target = _Target(p, log_p, pairs)
    runner._kl_target = target
    return target


def _log_weights(emb, pairs):
    import torch

    i, j = pairs
    with torch.no_grad():
        limit = math.sqrt(torch.finfo(emb.dtype).max / emb.shape[1]) / 4
        ordinary = emb.abs().max() < limit
    if ordinary:
        return -torch.log1p((emb[i] - emb[j]).square().sum(dim=1))

    # Half before subtraction, then factor out each pair's own scale.
    # This keeps 1 + d² in the original coordinate units even when d²
    # overflows and other pairs coincide or remain close together.
    half = emb * 0.5
    delta = half[i] - half[j]
    with torch.no_grad():
        scale = delta.abs().amax(dim=1).clamp_min(0.5)
    squared = (delta / scale[:, None]).square().sum(dim=1)
    return -2 * (scale.log() + math.log(2)) - (squared + (0.5 / scale).square()).log()


def _sne_log_probabilities(emb, p):
    import torch

    # Direct coordinate differences preserve tiny separations at large offsets.
    # Work feature by feature to avoid an extra n x n x d allocation.
    def squared_distances(points):
        return sum((v[:, None] - v[None, :]).square() for v in points.unbind(1))

    limit = math.sqrt(torch.finfo(emb.dtype).max / emb.shape[1]) / 4
    with torch.no_grad():
        peak = emb.abs().max().item()
    if peak < limit:
        logits = -squared_distances(emb)
        logits.fill_diagonal_(-math.inf)
    else:
        # Some distances may overflow even though every relevant row gap
        # is representable. Scale only rows whose nearest square overflows,
        # so a distant outlier cannot erase short distances in other rows.
        with torch.no_grad():
            base = emb.clone()
            logits = -squared_distances(base)
            logits.fill_diagonal_(-math.inf)
            large = ~torch.isfinite(logits.amax(dim=1))
            if large.any():
                scale = math.ldexp(1.0, math.frexp(peak)[1] - 1)
                distances = squared_distances(base / scale)
                distances.fill_diagonal_(math.inf)
                rows = distances[large]
                gaps = rows.amin(dim=1, keepdim=True) - rows
                logits[large] = (gaps * scale) * scale
            if ((p > 0) & ~torch.isfinite(logits)).any():
                raise ValueError(
                    "SNE KL exceeds the finite range for this coordinate scale"
                )

        # Expand each square around a fixed base. The row shifts cancel
        # in softmax. This retains both derivatives without scale² in
        # backward, even for equal distances greater than sqrt(max).
        for v, half in zip((emb - base).unbind(1), (base * 0.5).unbind(1), strict=True):
            change = v[:, None] - v[None, :]
            linear = change * (half[:, None] - half[None, :])
            logits = logits - (change.square() + 4 * linear)
    return torch.log_softmax(logits, dim=1)


def kl_loss(runner, emb, *, inspection=None):
    from ._pair_cpu import divergence

    target = _target(runner, emb)
    if inspection is not None and target.p.ndim == 1:
        from ._training_mps import pairs

        return pairs(
            emb,
            target,
            "kl_div",
            inspection,
            lambda points: _torch_loss(points, target),
        )
    return divergence(
        emb, target.p, target.log_p, lambda points: _torch_loss(points, target)
    )


def _torch_loss(emb, target):
    import torch

    p, log_p, pairs = target
    if pairs is None and p.ndim == 1:
        pairs = torch.triu_indices(len(emb), len(emb), 1, device=emb.device)
    if pairs is None:
        log_q = _sne_log_probabilities(emb, p)
    else:
        logits = _log_weights(emb, pairs)
        # The fused CPU float32 reduction can lose small differences when
        # millions of nearly uniform weights share a normalizer.
        if logits.dtype == torch.float32:
            log_q = logits - torch.logsumexp(logits, dim=0)
        else:
            log_q = torch.log_softmax(logits, dim=0)
    delta = log_q - log_p
    if pairs is None:
        # Self-pairs have log Q = -inf, as can extreme zero-mass pairs.
        delta = delta.masked_fill(p == 0, 0)
    loss = -torch.dot(p.flatten(), delta.flatten())
    distributions = len(emb) if pairs is None else 1
    if loss < distributions * math.sqrt(torch.finfo(emb.dtype).eps):
        # Near equality sum q - p - p log(q/p) without cancellation.
        # Zero-p pairs contribute q here. Bound the unused expm1 branch.
        t = delta.clamp(-0.5, 0.5)
        loss = torch.where(
            (p > 0) & (delta.abs() < 0.5),
            p * (t.expm1() - t),
            log_q.exp() - p * (1 + delta),
        ).sum()
    if not torch.isfinite(loss):
        raise ValueError("KL exceeds the finite range")
    return loss
