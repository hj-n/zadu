"""First-order Spearman surrogate over all unordered distances."""

import numpy as np
from numba import njit

from .backends import NumpyResourceProvider
from .kernels import pair_ranks, spearman
from .kernels.pearson import scaled_points
from .measures.utils.validation import validate_positive_real


def _target(runner):
    cached = getattr(runner, "_srho_target", None)
    if cached is None:
        if runner.geodesic:
            d = NumpyResourceProvider.condensed_distances(runner.orig, geodesic=True)
        else:
            d = pair_ranks.condensed(scaled_points(runner.orig))
        spearman.validate_distances(d)
        cached = pair_ranks.ranks(d)
        cached -= (len(d) + 1) / 2
        cached /= np.linalg.norm(cached)
        runner._srho_target = cached
    return cached


@njit(cache=True, nogil=True)
def _ranks(d, width):
    """Sum clipped comparisons in sorted order, omitting a common factor 1/2."""
    m = len(d)
    ranks = np.empty_like(d)
    lo = hi = 0
    delta = 0.0
    previous = d[0]
    for i, value in enumerate(d):
        # Remove departing terms before moving the center. All retained
        # differences are small even when two clusters are far apart.
        while lo < hi and value - d[lo] >= width:
            delta -= previous - d[lo]
            lo += 1
        if lo == hi:
            delta = 0.0
        delta += (hi - lo) * (value - previous)
        while hi < m and d[hi] - value < width:
            delta += value - d[hi]
            hi += 1
        ranks[i] = lo - (m - hi) + delta / width
        previous = value
    return ranks


@njit(cache=True, nogil=True)
def _pullback(d, width, upstream):
    """Each active comparison contributes opposite derivatives to its endpoints."""
    result = np.empty_like(d)
    lo = hi = 0
    total = 0.0
    for i, value in enumerate(d):
        while lo < hi and value - d[lo] >= width:
            total -= upstream[lo]
            lo += 1
        if lo == hi:
            total = 0.0
        while hi < len(d) and d[hi] - value < width:
            total += upstream[hi]
            hi += 1
        result[i] = ((hi - lo) * upstream[i] - total) / width
    return result


@njit(cache=True, nogil=True)
def _coordinates(y, distances, weights):
    gradient = np.zeros_like(y)
    p = 0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if distances[p] > 0:
                for k in range(y.shape[1]):
                    change = ((y[i, k] - y[j, k]) / distances[p]) * weights[p]
                    gradient[i, k] += change
                    gradient[j, k] -= change
            p += 1
    return gradient


def srho_loss(runner, emb, temperature, history=None):
    import torch

    from ._pair_loss import _projection_unit
    from ._rank_loss import _first_order

    tau = validate_positive_real(
        0.05 if temperature is None else temperature, "temperature"
    )
    if len(emb) < 3:
        raise ValueError("Spearman correlation requires at least three observations")
    target = _target(runner)
    unit = _projection_unit(emb, "Spearman")
    y = emb.detach().cpu().double().numpy()
    if unit < 1:
        y = np.where(y.max(axis=0) == y.min(axis=0), 0.0, y)
    y = np.ascontiguousarray(y / unit)
    distances = pair_ranks.condensed(y)
    spearman.validate_distances(distances)
    ids, d, _ = pair_ranks.order(distances)
    squared = float(d @ d)
    rms = (squared / len(d)) ** 0.5
    width = tau * rms
    if width < np.finfo(float).tiny:
        raise ValueError("temperature is too small for float64")
    # When all comparisons are linear, any larger width cancels from
    # the correlation. Keep differences representable at extreme tau.
    span = float(d[-1] - d[0])
    if width > span:
        width = 2 * span
    ranks = _ranks(d, width)
    ranks -= ranks.mean()
    norm = np.linalg.norm(ranks)
    ranks /= norm
    residual = ranks - target[ids]
    loss = 0.5 * float(residual @ residual)
    if history is not None:
        history.setdefault("soft_spearman_rho", []).append(1.0 - loss)
    gradient = None
    if torch.is_grad_enabled() and emb.requires_grad:
        residual -= (residual @ ranks) * ranks
        residual -= residual.mean()
        weights = _pullback(d, width, residual / norm)
        # Differentiate the global RMS as well as each comparison.
        weights -= d * ((weights @ d) / squared)
        unsorted = np.empty_like(weights)
        unsorted[ids] = weights
        gradient = _coordinates(y, distances, unsorted) / unit
    return _first_order(emb, "Spearman", loss, gradient)
