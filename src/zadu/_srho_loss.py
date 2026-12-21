"""First-order Spearman surrogate over all unordered distances."""

import numpy as np
from numba import njit

from ._pair_cpu import _parallel, cpu_pool, row_blocks
from .backends import NumpyResourceProvider
from .kernels import pair_ranks, spearman
from .kernels.pearson import scaled_points
from .measures.utils.validation import validate_positive_real


def _target(runner):
    cached = getattr(runner, "_srho_target", None)
    if cached is None:
        order = runner._resource_cache.original_pair_order()
        if order is not None and runner._resource_cache.provider.name == "numpy":
            if order.min_distance == order.max_distance:
                raise ValueError(
                    "Spearman correlation is undefined for constant distances"
                )
            cached = np.empty_like(order.sorted_ranks)
            cached[order.indices] = order.sorted_ranks
        else:
            if runner.geodesic:
                d = NumpyResourceProvider.condensed_distances(
                    runner.orig, geodesic=True
                )
            else:
                d = pair_ranks.condensed(scaled_points(runner.orig))
            spearman.validate_distances(d)
            cached = pair_ranks.ranks(d)
        cached -= (len(cached) + 1) / 2
        cached /= np.linalg.norm(cached)
        runner._srho_target = cached
    return cached


@njit(cache=True, nogil=True)
def _first(d, width, start):
    # Binary search using the comparison itself. Rounding d[start] - width
    # before search can change which endpoint is exactly at the cutoff.
    lo, hi = 0, start
    while lo < hi:
        mid = (lo + hi) // 2
        if d[start] - d[mid] >= width:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _rank_range(d, width, ranks, bounds, start, stop):
    """Sum clipped comparisons in sorted order, omitting a common factor 1/2."""
    m = len(d)
    lo = hi = _first(d, width, start)
    delta = 0.0
    previous = d[start]
    for i in range(start, stop):
        value = d[i]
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
        if len(bounds):
            bounds[i, 0], bounds[i, 1] = lo, hi


def _ranks(d, width):
    ranks = np.empty_like(d)
    _rank_range(d, width, ranks, np.empty((0, 2), dtype=np.int32), 0, len(d))
    return ranks


@njit(cache=True, nogil=True)
def _weight_range(bounds, width, upstream, weights, start, stop):
    """Reuse the exact forward comparison windows for the transpose."""
    lo = hi = bounds[start, 0]
    total = 0.0
    for i in range(start, stop):
        left, right = bounds[i, 0], bounds[i, 1]
        while lo < hi and lo < left:
            total -= upstream[lo]
            lo += 1
        if lo == hi:
            total = 0.0
            lo = hi = left
        while hi < right:
            total += upstream[hi]
            hi += 1
        weights[i] = ((hi - lo) * upstream[i] - total) / width


def _pullback(d, width, upstream):
    bounds = np.empty((len(d), 2), dtype=np.int64)
    result = np.empty_like(d)
    _rank_range(d, width, result, bounds, 0, len(d))
    _weight_range(bounds, width, upstream, result, 0, len(d))
    return result


@njit(cache=True, nogil=True)
def _residual(ranks, norm, target, ids, out, start, stop):
    for i in range(start, stop):
        ranks[i] /= norm
        out[i] = ranks[i] - target[ids[i]]


@njit(cache=True, nogil=True)
def _unorder(ids, weights, d, radial, result, start, stop):
    for i in range(start, stop):
        result[ids[i]] = weights[i] - radial * d[i]


@njit(cache=True, nogil=True)
def _coordinates(y, distances, weights, start, stop):
    gradient = np.zeros_like(y)
    n = len(y)
    for i in range(start, stop):
        p = i * (2 * n - i - 1) // 2
        for j in range(i + 1, n):
            if distances[p] > 0:
                for k in range(y.shape[1]):
                    change = ((y[i, k] - y[j, k]) / distances[p]) * weights[p]
                    gradient[i, k] += change
                    gradient[j, k] -= change
            p += 1
    return gradient


@njit(cache=True, nogil=True)
def _partition(d, low, scale, offsets, staged, sources, worker, count):
    row = offsets[worker]
    for i in range(len(d) * worker // count, len(d) * (worker + 1) // count):
        key = min(int((d[i] - low) * scale), len(row) - 1)
        if staged is not None:
            pos = row[key]
            staged[pos] = d[i]
            sources[pos] = i
        row[key] += 1


@njit(cache=True, nogil=True)
def _refine(staged, sources, ends, values, ids, worker, count):
    for bucket in range(worker, len(ends), count):
        start = 0 if bucket == 0 else ends[bucket - 1]
        end = ends[bucket]
        if start == end:
            continue
        part = staged[start:end]
        low, high = part.min(), part.max()
        if low == high:
            values[start:end] = part
            ids[start:end] = sources[start:end]
            continue
        scale = (len(part) - 1) / (high - low)
        if not np.isfinite(scale) or not pair_ranks._distribute(
            part, low, scale, sources[start:end], ids[start:end], values[start:end]
        ):
            return False
    return True


def _parallel_order(d, workers):
    # Within each coarse bucket, place contiguous source chunks in
    # input order. The second stable pass compares unrounded distances.
    low, high = float(d.min()), float(d.max())
    bins = 256
    if low == high:
        return None
    scale = bins / (high - low)
    if not np.isfinite(scale):
        return None
    pool = cpu_pool(workers)
    ranges = [(i, workers) for i in range(workers)]
    counts = np.zeros((workers, bins), dtype=np.int32)
    _parallel(pool, _partition, (d, low, scale, counts, None, None), ranges)
    cumulative = counts.T.cumsum(dtype=np.int32).reshape(bins, workers).T
    offsets = cumulative - counts
    staged = np.empty_like(d)
    sources = np.empty(len(d), dtype=np.int32)
    _parallel(pool, _partition, (d, low, scale, offsets, staged, sources), ranges)
    values = np.empty_like(d)
    ids = np.empty_like(sources)
    if all(
        _parallel(pool, _refine, (staged, sources, cumulative[-1], values, ids), ranges)
    ):
        return ids, values
    return None


def _order(distances, workers=1):
    if workers > 1 and 120000 <= len(distances) <= np.iinfo(np.int32).max:
        result = _parallel_order(distances, workers)
        if result is not None and not np.any(result[1][1:] < result[1][:-1]):
            return result
    # Short vectors also benefit from the evaluator's verified bucket
    # order. A skewed distribution falls back to the general sort.
    if 4096 <= len(distances) < 524288:
        low, high = float(distances.min()), float(distances.max())
        scale = (len(distances) - 1) / (high - low)
        if np.isfinite(scale):
            result = pair_ranks._bucket_order(distances, low, scale)
            if result is not None and not np.any(result[1][1:] < result[1][:-1]):
                return result
    return pair_ranks.order(distances)[:2]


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
    workers = min(4, torch.get_num_threads(), max(1, len(distances) // 60000))
    ids, d = _order(distances, workers)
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
    m = len(d)
    need_grad = torch.is_grad_enabled() and emb.requires_grad
    index = np.int32 if m <= np.iinfo(np.int32).max else np.int64
    bounds = np.empty((m if need_grad else 0, 2), dtype=index)
    ranks = np.empty_like(d)
    residual = np.empty_like(d)
    pool = cpu_pool(workers)
    row_blocks(pool, workers, m, _rank_range, d, width, ranks, bounds)
    ranks -= ranks.mean()
    norm = np.linalg.norm(ranks)
    row_blocks(pool, workers, m, _residual, ranks, norm, target, ids, residual)
    loss = 0.5 * float(residual @ residual)
    if history is not None:
        history.setdefault("soft_spearman_rho", []).append(1.0 - loss)
    gradient = None
    if need_grad:
        ranks *= residual @ ranks
        residual -= ranks
        residual -= residual.mean()
        residual /= norm
        # Reuse ranks and residual as sorted and unsorted weights.
        row_blocks(pool, workers, m, _weight_range, bounds, width, residual, ranks)
        radial = float(ranks @ d) / squared
        row_blocks(pool, workers, m, _unorder, ids, ranks, d, radial, residual)
        gradient = (
            sum(row_blocks(pool, workers, len(y), _coordinates, y, distances, residual))
            / unit
        )
    return _first_order(emb, "Spearman", loss, gradient)
