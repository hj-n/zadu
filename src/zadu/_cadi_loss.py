"""Fixed-triplet and full-population CADI coordinate objectives."""

from functools import partial

import numpy as np
from numba import njit

from .kernels import cadi
from .measures.utils.validation import validate_labels


@njit
def _sample(x, blocks, rng, count, legacy):
    indices = np.empty((3, count), dtype=np.int64)
    targets = np.empty(count)
    for t in range(count):
        i, j, k = cadi.draw(blocks, rng, legacy)
        indices[0, t], indices[1, t], indices[2, t] = i, j, k
        targets[t] = cadi._get_cosine(x, i, j, k, 0.0 if legacy else 1.0)
    return indices, targets


def _directions(anchor, endpoint):
    import torch

    delta = endpoint - anchor
    with torch.no_grad():
        scale = delta.abs().amax(dim=-1, keepdim=True)
    if not torch.isfinite(scale).all():
        # Opposite finite extremes can overflow on subtraction. Only change
        # units for those rays, preserving tiny rays in the same batch.
        delta = torch.where(scale.isinf(), endpoint / 2 - anchor / 2, delta)
        scale = delta.detach().abs().amax(dim=-1, keepdim=True)
    if (scale == 0).any():
        raise ValueError(
            "CADI cannot differentiate a zero-length projected ray. "
            "Choose coordinates with distinct anchors and endpoints."
        )
    # Any fixed positive divisor cancels in unit-vector normalization.
    scaled = delta / scale
    return scaled / torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)


def _sample_loss(y, *, indices, targets, divisor):
    i, j, k = indices
    anchor = y.index_select(0, i)
    u = _directions(anchor, y.index_select(0, j))
    v = _directions(anchor, y.index_select(0, k))
    cosine = (u * v).sum(dim=1).clamp(-1, 1)
    return (cosine - targets).square().mean() / divisor


def _block(y, *, x, anchors, endpoints):
    """Sum both orders of each endpoint pair. Exclude the diagonal."""
    import torch

    u, zero = cadi._rays(x, anchors, endpoints)
    target = np.clip(u @ u.swapaxes(1, 2), -1, 1)
    target[zero[:, :, None] | zero[:, None, :]] = 1.0
    i = torch.as_tensor(anchors, device=y.device)
    j = torch.as_tensor(endpoints, device=y.device)
    v = _directions(y[i, None], y[j])
    cosine = (v @ v.transpose(1, 2)).clamp(-1, 1)
    diff = cosine - y.new_tensor(target)
    diff.diagonal(dim1=1, dim2=2).zero_()
    return diff.square().sum()


_BLOCK_SIZE = 524288


def _exact_loss(y, *, x, blocks, divisor):
    import torch

    ids, sizes, offsets, eligible, mass = blocks
    total = y.new_zeros(())
    # Recompute large blocks in backward instead of retaining a cubic graph
    # of cosine matrices. Bind the row IDs separately for each recomputation.
    recompute = torch.is_grad_enabled() and y.requires_grad and mass[-1] > _BLOCK_SIZE
    if recompute:
        from torch.utils.checkpoint import checkpoint

    for b in eligible:
        start, m = offsets[b], sizes[b]
        endpoints = ids[start : start + m]
        outside = np.concatenate((ids[:start], ids[start + m :]))
        batch = max(1, _BLOCK_SIZE // (m * max(m, x.shape[1], y.shape[1])))
        for pos in range(0, len(outside), batch):
            block = partial(
                _block, x=x, anchors=outside[pos : pos + batch], endpoints=endpoints
            )
            total = total + (
                checkpoint(block, y, use_reentrant=False) if recompute else block(y)
            )
    return total / (2 * int(mass[-1]) * divisor)


def prepare_cadi(runner, emb, label, *, gather=False):
    """Freeze just this call's labels and draws, including for a mutable RNG."""
    import torch

    if label is None:
        raise ValueError("label is required for CADI")
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    blocks = cadi.layout(validate_labels(label, len(emb), min_classes=2))
    x = np.asarray(runner.orig, dtype=np.float64)
    params = runner._metrics[0].params
    mode = params["sampling"]
    divisor = 1 if params["scale"] == "paper" else 4
    if mode == "exact":
        return partial(_exact_loss, x=x, blocks=blocks, divisor=divisor)
    seed = params["random_seed"]
    # A mutable generator and an unseeded draw must advance on every call.
    # The ordered indices and sizes determine the complete sampling layout.
    key = None
    if isinstance(seed, (int, np.integer)):
        key = (
            int(seed),
            gather,
            mode,
            params["n_triplets"],
            divisor,
            emb.device,
            emb.dtype,
            blocks[0].tobytes(),
            blocks[1].tobytes(),
        )
        cached = getattr(runner, "_cadi_target", None)
        if cached is not None and cached[0] == key:
            return cached[1]
    rng = np.random.default_rng(seed)
    indices, targets = _sample(x, blocks, rng, params["n_triplets"], mode == "legacy")
    with torch.inference_mode(False), torch.no_grad():
        objective = partial(
            _sample_loss,
            indices=torch.as_tensor(indices, device=emb.device),
            targets=emb.new_tensor(targets),
            divisor=divisor,
        )
        if gather:
            # Invert the fixed triplets once for deterministic per-point sums.
            order, offsets = _incidence(indices.ravel(), len(emb))
            objective.gather = tuple(
                torch.as_tensor(a, device=emb.device) for a in (order, offsets)
            )
    if key is not None:
        runner._cadi_target = key, objective
    return objective


@njit(cache=True)
def _incidence(ids, n):
    offsets = np.zeros(n + 1, dtype=np.int32)
    for i in ids:
        offsets[i + 1] += 1
    for i in range(n):
        offsets[i + 1] += offsets[i]
    pos = offsets.copy()
    order = np.empty(len(ids), dtype=np.int32)
    for j, i in enumerate(ids):
        order[pos[i]] = j
        pos[i] += 1
    return order, offsets
