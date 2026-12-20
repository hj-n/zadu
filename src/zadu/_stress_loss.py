"""Experimental, full-batch PyTorch loss for Normalized Stress."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .backends import NumpyResourceProvider
from .kernels.stress import point_exponent, repair_short_lengths, scale_points

if TYPE_CHECKING:
    import torch

    from .zadu import ZADU


@dataclass(frozen=True)
class _StressTarget:
    lengths: torch.Tensor
    original_norm: torch.Tensor
    unit: float
    pairs: torch.Tensor


def _target(runner: ZADU, emb: torch.Tensor) -> _StressTarget:
    import torch

    cached = getattr(runner, "_stress_target", None)
    if cached is not None and (cached.lengths.device, cached.lengths.dtype) == (
        emb.device,
        emb.dtype,
    ):
        return cached

    # Use the same binary distance units in both spaces. Pick the unit from
    # the fixed data only, so changing the scale of Y still changes the loss.
    x = runner.orig
    exponent = 0 if runner.geodesic else point_exponent(x)
    points = scale_points(x, exponent)
    u = NumpyResourceProvider.condensed_distances(points, geodesic=runner.geodesic)
    if not runner.geodesic:
        repair_short_lengths(u, points)
    peak = float(u.max())
    if not peak > 0:
        raise ValueError("Stress is undefined when all original distances are zero")
    unit_exponent = exponent + math.frexp(peak)[1] - 1
    if emb.dtype == torch.float32 and not -149 <= unit_exponent <= 128:
        raise ValueError("Original distance scale requires a float64 embedding")
    unit_exponent = min(unit_exponent, 127 if emb.dtype == torch.float32 else 1023)
    unit = math.ldexp(1.0, unit_exponent)
    np.ldexp(u, exponent - unit_exponent, out=u)

    # A first call under inference_mode must not poison later training calls.
    with torch.inference_mode(False), torch.no_grad():
        lengths = torch.as_tensor(u, dtype=emb.dtype, device=emb.device)
        pairs = torch.triu_indices(len(x), len(x), 1, device=emb.device)
        target = _StressTarget(lengths, torch.linalg.vector_norm(lengths), unit, pairs)
    runner._stress_target = target
    return target


def squared_stress(runner: ZADU, emb: torch.Tensor) -> torch.Tensor:
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise ImportError("ZADU.loss requires PyTorch. Install zadu[torch].") from exc

    if not isinstance(emb, torch.Tensor) or emb.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise TypeError("emb must be a float32 or float64 PyTorch tensor")
    if emb.ndim != 2 or emb.shape[0] != len(runner.orig) or emb.shape[1] == 0:
        raise ValueError(f"emb must have shape ({len(runner.orig)}, d) with d >= 1")
    if not torch.isfinite(emb).all():
        raise ValueError("emb must contain only finite values")

    target = _target(runner, emb)
    i, j = target.pairs
    # Scale down before subtraction to avoid overflow. Scale up afterwards
    # so a large constant feature cannot overflow when distances are tiny.
    if target.unit >= 1:
        points = emb / target.unit
        delta = points[i] - points[j]
    else:
        delta = (emb[i] - emb[j]) / target.unit

    # ||d|| = s ||d/s|| for any fixed s > 0. Keep short, nonzero pairs
    # distinct even if squaring their coordinates directly would underflow.
    with torch.no_grad():
        scale = delta.abs().amax(dim=1)
        if not scale.any():
            warnings.warn(
                "All embedding points coincide. The zero gradient cannot separate "
                "them. Choose a noncollapsed initialization.",
                RuntimeWarning,
                stacklevel=3,
            )
        # Leave ordinary lengths untouched. A power-of-two factor keeps
        # extreme values away from overflow in both forward and backward.
        limit = 2.0 ** (math.frexp(torch.finfo(delta.dtype).max)[1] // 4)
        scale = torch.where(
            scale > limit, limit, torch.where(scale < 1 / limit, scale.sqrt(), 1.0)
        )
        scale = torch.where(scale == 0, 1.0, scale)
    v = torch.linalg.vector_norm(delta / scale[:, None], dim=1) * scale
    # Normalize before squaring. The unnormalized sum can overflow even
    # when the final ratio and its derivatives are representable.
    loss = ((v - target.lengths) / target.original_norm).square().sum()
    if not torch.isfinite(loss):
        raise ValueError(
            "Squared Stress exceeds the finite range. Check distance units."
        )
    return loss
