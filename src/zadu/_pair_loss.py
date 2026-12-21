"""Experimental, full-batch PyTorch losses for pairwise distance measures."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from decimal import localcontext
from typing import TYPE_CHECKING

import numpy as np

from .backends import NumpyResourceProvider
from .engine.resources import Space
from .kernels.pearson import _shifted_lengths, scaled_points
from .kernels.stress import point_exponent, repair_short_lengths, scale_points

if TYPE_CHECKING:
    import torch

    from .zadu import ZADU


@dataclass(frozen=True)
class _PairTarget:
    lengths: torch.Tensor
    original_norm: torch.Tensor
    unit: float
    pairs: torch.Tensor | None
    mean: float


def _precise_shifts(points, unit=None):
    """Recover sub-ulp distance gaps using the evaluation kernel."""
    with localcontext() as ctx:
        ctx.prec = 64
        gaps = list(_shifted_lengths(points, None, unit=unit))
        peak = max(map(abs, gaps))
        if not peak:
            raise ValueError("Pearson correlation is undefined for constant distances")
        values = [float(gap / peak) for gap in gaps]
        return np.asarray(values), float(peak.sqrt()) if unit is not None else None


def _check_distance_gradient(gradient):
    import torch

    if gradient is not None and not torch.isfinite(gradient).all():
        raise FloatingPointError(
            "Pearson distance gradient exceeds the tensor range for nearly constant distances"
        )
    return gradient


def _center_projection(emb, lengths, unit):
    """Center lengths, preserving the norm graph even in the precision fallback."""
    import torch

    with torch.no_grad():
        lo, hi = torch.aminmax(lengths)
        narrow = hi - lo <= 1e-3 * hi
    if narrow:
        # Use the high-precision value at this point, and the change in
        # differentiable lengths from this point. Mean subtraction removes
        # the reference length. The two fixed divisors cancel in normalization
        # and avoid representing a gap smaller than the dtype directly.
        with torch.no_grad():
            gaps, scale = _precise_shifts(emb, unit)
            anchor = lengths.clone()
            offsets = lengths.new_tensor(gaps)
        if not scale:
            raise ValueError(
                "Pearson distance variation is below the available precision"
            )
        # A finite score can have a derivative outside the tensor range.
        # Fail before a nonfinite coefficient reaches the norm backward.
        if lengths.requires_grad:
            lengths.register_hook(_check_distance_gradient)
        lengths = offsets + ((lengths - anchor) / scale) / scale
    return lengths - lengths.mean()


def _target(runner: ZADU, emb: torch.Tensor, *, metric: str) -> _PairTarget:
    import torch

    cached = getattr(runner, "_pair_target", None)
    if cached is not None and (cached.lengths.device, cached.lengths.dtype) == (
        emb.device,
        emb.dtype,
    ):
        return cached

    # Ordinary Stress shares this unit with Y. Fitted Stress can use
    # independent units even when the physical X/Y ratio overflows.
    x = runner.orig
    exponent = 0 if runner.geodesic else point_exponent(x)
    points = scale_points(x, exponent)
    # Single-spec NumPy runners can already own exactly these distances.
    # Pearson evaluation may scale by a constant column, while the training
    # unit ignores constant columns. Keep the independent path in that case.
    cache = runner._resource_cache
    original = cache.condensed_pairs(Space.ORIGINAL)
    reuse = original is not None and cache.provider.name == "numpy"
    if reuse and metric == "pr" and not runner.geodesic:
        reuse = exponent == 0 and scaled_points(x) is x
    # The normalizations below are in-place. Never change the measure cache.
    u = (
        original.copy()
        if reuse
        else NumpyResourceProvider.condensed_distances(points, geodesic=runner.geodesic)
    )
    if not runner.geodesic:
        repair_short_lengths(u, points)
    peak = float(u.max())
    if not peak > 0:
        raise ValueError(f"{metric} is undefined when all original distances are zero")
    if metric == "pr":
        if not runner.geodesic and peak - u.min() <= 1e-3 * peak:
            u, _ = _precise_shifts(x)
        else:
            u -= u[0]
        u -= u.mean()
        variation = np.max(np.abs(u))
        if not variation:
            raise ValueError(
                "Pearson correlation is undefined for constant original distances"
            )
        u /= variation
        unit = 1.0
    elif metric == "sn_stress":
        # The physical unit of X is immaterial, even if it is outside
        # the embedding dtype. Fit entirely in rescaled distance units.
        np.ldexp(u, 1 - math.frexp(peak)[1], out=u)
        unit = 1.0
    else:
        unit_exponent = exponent + math.frexp(peak)[1] - 1
        if emb.dtype == torch.float32 and not -149 <= unit_exponent <= 128:
            raise ValueError("Original distance scale requires a float64 embedding")
        unit_exponent = min(unit_exponent, 127 if emb.dtype == torch.float32 else 1023)
        unit = math.ldexp(1.0, unit_exponent)
        np.ldexp(u, exponent - unit_exponent, out=u)

    # A first call under inference_mode must not poison later training calls.
    with torch.inference_mode(False), torch.no_grad():
        lengths = torch.as_tensor(u, dtype=emb.dtype, device=emb.device)
        pairs = (
            None
            if emb.device.type in ("cpu", "mps")
            else torch.triu_indices(len(x), len(x), 1, device=emb.device)
        )
        mean = (
            lengths.mean(dtype=torch.float64).item()
            if metric == "pr" and emb.device.type == "cpu"
            else 0.0
        )
        target = _PairTarget(
            lengths, torch.linalg.vector_norm(lengths), unit, pairs, mean
        )
    runner._pair_target = target
    return target


def _projection_unit(emb: torch.Tensor, metric: str, *, allow_collapsed=False) -> float:
    """Pick binary units independently of X for the scale-invariant score."""
    import torch

    # A numerical change of units, not the least-squares fit. Constant
    # features do not contribute to any length and may have huge offsets.
    from ._pair_cpu import eligible, planar_peak

    if eligible(emb) and emb.dtype in (torch.float32, torch.float64):
        peak = planar_peak(emb.detach().numpy())
    else:
        with torch.no_grad():
            lo, hi = emb.amin(dim=0), emb.amax(dim=0)
            peak = (
                torch.where(lo != hi, torch.maximum(lo.abs(), hi.abs()), 0.0)
                .max()
                .item()
            )
    if not peak:
        if allow_collapsed:
            return 1.0
        raise ValueError(f"{metric} is undefined for a collapsed embedding")
    return math.ldexp(1.0, math.frexp(peak)[1] - 1)


HOST_OBJECTIVES = frozenset({"srho", "topo", "l_tnc", "gi"})


def pair_loss(
    runner: ZADU, emb: torch.Tensor, *, label=None, objective=None, temperature=None
) -> torch.Tensor:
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
    metric = runner._definitions[0].alias
    if emb.device.type == "mps" and metric in HOST_OBJECTIVES:
        # These objectives already require host geometry or float64 order.
        # Validate and differentiate there before returning the scalar. The
        # two transfers remain in the graph for higher-order derivatives.
        return pair_loss(
            runner, emb.cpu(), label=label, objective=objective, temperature=temperature
        ).to(emb.device)

    inspection = None
    if emb.device.type == "mps":
        from ._training_mps import inspect

        inspection = inspect(emb)
    if inspection is None and not torch.isfinite(emb).all():
        raise ValueError("emb must contain only finite values")

    if inspection is not None:
        from . import _profile_mps

        params = runner._metrics[0].params
        if _profile_mps.supports(metric, params):
            if metric == "cadi" and not isinstance(
                params["random_seed"], (int, np.integer)
            ):
                inspection.peak()
            return _profile_mps.prepare(runner, emb, label, temperature).loss(
                emb, inspection
            )
        if metric in ("ivm", "dtm") or (
            metric == "kl_div" and params["method"] != "tsne"
        ):
            inspection.peak()
    if metric == "l_tnc":
        from ._l_tnc_loss import prepare_l_tnc

        return prepare_l_tnc(runner, label, objective, temperature)(emb)
    if metric == "dsc":
        from ._dsc_loss import dsc_loss, prepare_dsc

        return dsc_loss(emb, *prepare_dsc(emb, label, temperature, runner))
    if metric == "cadi":
        from ._cadi_loss import prepare_cadi

        return prepare_cadi(runner, emb, label)(emb)
    if metric == "ivm":
        if runner._metrics[0].params["measure"] == "calinski_harabasz":
            from ._ivm_loss import ch_loss, groups

            return ch_loss(emb, groups(emb, label, runner))[0]

        if runner._metrics[0].params["measure"] == "davies_bouldin":
            from ._db_loss import db_loss
            from ._ivm_loss import groups

            return db_loss(emb, groups(emb, label, runner), runner._metrics[0].params)

        from ._silhouette_loss import silhouette_loss

        return silhouette_loss(
            emb,
            label,
            _projection_unit(emb, "Silhouette", allow_collapsed=True),
            runner,
        )
    if metric == "ca_tnc":
        from ._rank_loss import rank_labels, rank_loss

        classes, _ = rank_labels(emb, label, class_aware=True, runner=runner)
        return rank_loss(
            runner,
            emb,
            objective,
            temperature,
            ca_classes=classes,
            inspection=inspection,
        )
    if metric == "nh":
        from ._rank_loss import prepare_nh, rank_loss

        target = prepare_nh(emb, label, runner._metrics[0].params["k"], runner)
        return rank_loss(
            runner, emb, objective, temperature, nh_target=target, inspection=inspection
        )
    if label is not None:
        raise ValueError(f"{metric} does not use label")
    if metric == "gi":
        from ._gi_loss import GapObjective

        return GapObjective(runner, objective, temperature)(emb)[0]
    if metric == "topo":
        from ._topo_loss import topo_loss

        return topo_loss(runner, emb)
    if metric == "srho":
        from ._srho_loss import srho_loss

        return srho_loss(runner, emb, temperature)
    if metric in {"tnc", "mrre", "lcmc", "nd"}:
        from ._rank_loss import rank_loss

        return rank_loss(runner, emb, objective, temperature, inspection=inspection)
    if metric == "nm_stress":
        peak = inspection.peak() if inspection is not None else None
        if peak is not None and 1e-8 <= peak <= 1e8:
            from ._fit_mps import stress

            return stress(runner, emb, math.ldexp(1.0, math.frexp(peak)[1] - 1))

        from ._nm_stress_loss import nm_stress_loss

        return nm_stress_loss(runner, emb, _projection_unit(emb, "Non-metric stress"))
    if metric == "proc":
        from ._proc_loss import proc_loss

        return proc_loss(runner, emb)
    if metric == "dtm":
        if runner._metrics[0].params["method"] == "chazal":
            from ._chazal_loss import chazal_loss

            return chazal_loss(runner, emb, _projection_unit(emb, "Chazal DTM"))
        from ._density_loss import density_l1

        return density_l1(runner, emb, _projection_unit(emb, "TopoAE DTM"))
    if metric == "kl_div":
        if runner._metrics[0].params["method"] == "density":
            from ._density_loss import density_kl

            return density_kl(runner, emb, _projection_unit(emb, "Density KL"))
        from ._kl_loss import kl_loss

        return kl_loss(runner, emb, inspection=inspection)

    target = _target(runner, emb, metric=metric)
    if inspection is not None:
        from ._training_mps import pairs

        def graph(points):
            scale = (
                target.unit if metric == "stress" else _projection_unit(points, metric)
            )
            return _torch_loss(points, target, metric, scale)

        return pairs(emb, target, metric, inspection, graph)
    unit = target.unit if metric == "stress" else _projection_unit(emb, metric)
    from ._pair_cpu import distance_loss

    def reference(points):
        return _torch_loss(points, target, metric, unit)

    return distance_loss(emb, target, metric, unit, reference)


def _torch_loss(emb, target, metric, unit):
    import torch

    pairs = target.pairs
    if pairs is None:
        pairs = torch.triu_indices(len(emb), len(emb), 1, device=emb.device)
    i, j = pairs
    # Scale down before subtraction to avoid overflow. Scale up afterwards
    # so a large constant feature cannot overflow when distances are tiny.
    if unit >= 1:
        points = emb / unit
        delta = points[i] - points[j]
    else:
        delta = (emb[i] - emb[j]) / unit

    # ||d|| = s ||d/s|| for any fixed s > 0. Keep short, nonzero pairs
    # distinct even if squaring their coordinates directly would underflow.
    with torch.no_grad():
        scale = delta.abs().amax(dim=1)
        if metric == "stress" and not scale.any():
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
    if metric == "pr":
        centered = _center_projection(emb, v, unit)
        direction = centered / torch.linalg.vector_norm(centered)
        # 1 - r without subtracting nearly equal scalars near perfect agreement.
        loss = 0.5 * (target.lengths / target.original_norm - direction).square().sum()
        if not torch.isfinite(loss):
            raise ValueError("Pearson loss exceeds the finite range")
        return loss
    if metric == "sn_stress":
        # One positive fit over all unordered pairs (Smelser et al., Eq. 4).
        # Keep both reductions and the fitted multiplier in the graph.
        # Direct residuals preserve tiny errors lost by 1 - cosine**2.
        uv = torch.dot(target.lengths, v)
        vv = torch.dot(v, v)
        if not (uv > 0) or not (vv > 0):
            raise ValueError(
                "Scale-normalized stress requires positive distance energy and dot product"
            )
        v = (uv / vv) * v

    # Normalize before squaring. The unnormalized sum can overflow even
    # when the final ratio and its derivatives are representable.
    loss = ((v - target.lengths) / target.original_norm).square().sum()
    if not torch.isfinite(loss):
        raise ValueError(
            "Squared Stress exceeds the finite range. Check distance units."
        )
    return loss
