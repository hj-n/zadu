"""First-order squared Kruskal Stress-1 with a fixed original order."""

import numpy as np
from numba import njit

from ._pair_cpu import _parallel, cpu_pool
from .kernels import isotonic, pair_ranks


@njit(cache=True)
def _sort_with_ids(keys, values, ids):
    """Keep the original pair ID of each fitted length through primary ties."""
    start = 0
    while start < len(keys):
        stop = start + 1
        while stop < len(keys) and keys[start] == keys[stop]:
            stop += 1
        if stop - start > 32:
            order = np.argsort(values[start:stop])
            values[start:stop] = values[start:stop][order]
            ids[start:stop] = ids[start:stop][order]
        elif stop - start > 1:
            for i in range(start + 1, stop):
                v, pair = values[i], ids[i]
                j = i
                while j > start and values[j - 1] > v:
                    values[j], ids[j] = values[j - 1], ids[j - 1]
                    j -= 1
                values[j], ids[j] = v, pair
        start = stop


@njit(cache=True)
def _project(keys, values, ids, primary, stack):
    """Fit in original-distance order and scatter back to condensed order."""
    weights, sums, errors = stack["weight"], stack["sum"], stack["error"]
    top, _ = isotonic._pool(keys, values, primary, 0, 1.0, weights, sums, errors)
    if not top:
        fitted = np.empty_like(values)
        for i in range(len(ids)):
            fitted[ids[i]] = values[i]
        return fitted
    return _scatter_levels(values, ids, stack, top)


def _check_gradient(gradient):
    import torch

    if gradient is not None and not torch.isfinite(gradient).all():
        raise FloatingPointError("Non-metric stress gradient exceeds the tensor range")
    return gradient


def _lengths(emb, unit):
    import torch

    # Drop constant features before scaling up to avoid overflowing offsets.
    if unit < 1:
        with torch.no_grad():
            varying = emb.amin(dim=0) != emb.amax(dim=0)
        emb = torch.where(varying, emb, 0.0)
        if emb.requires_grad and unit < torch.finfo(emb.dtype).tiny:
            emb.register_hook(_check_gradient)
    points = emb / unit
    # Short but nonzero distances can underflow when squared. MPS also needs a
    # portable alternative to pdist.
    with torch.no_grad():
        small = torch.where(points != 0, points.abs(), torch.inf).amin()
        info = torch.finfo(points.dtype)
    if points.device.type != "mps" and small > info.tiny**0.5 / info.eps:
        return torch.pdist(points)
    i, j = torch.triu_indices(len(points), len(points), 1, device=points.device)
    delta = points[i] - points[j]
    scale = delta.detach().abs().amax(dim=1)
    scale = torch.where(scale == 0, 1.0, scale)
    return torch.linalg.vector_norm(delta / scale[:, None], dim=1) * scale


def _checked_order(runner):
    order = runner._resource_cache.original_pair_order()
    if order is None:
        raise NotImplementedError(
            "Non-metric stress optimization requires an in-memory pair order"
        )
    if order.max_distance <= 0:
        raise ValueError(
            "Non-metric stress is undefined when all original distances are zero"
        )
    return order


@njit(cache=True, nogil=True)
def _local_pool(keys, values, ids, primary, stack, start, stop):
    """Fit a sorted interval containing complete original tie groups."""
    section = stack[start:stop]
    v = values[start:stop]
    if primary:
        _sort_with_ids(keys[start:stop], v, ids[start:stop])
    top, _ = isotonic._pool(
        keys[start:stop],
        v,
        primary,
        0,
        1.0,
        section["weight"],
        section["sum"],
        section["error"],
    )
    return top


@njit(cache=True, nogil=True)
def _join_pools(stack, starts, sizes):
    # A PAVA block cannot split when its interval is extended. Feed the
    # local blocks in order through the same compensated merge as _pool.
    weights, sums, errors = stack["weight"], stack["sum"], stack["error"]
    top = 0
    for part in range(len(sizes)):
        for i in range(starts[part], starts[part] + sizes[part]):
            w, s, e = weights[i], sums[i], errors[i]
            while top:
                left = top - 1
                if (sums[left] + errors[left]) / weights[left] <= (s + e) / w:
                    break
                s, e = isotonic._add(s, sums[left], e + errors[left])
                w += weights[left]
                top -= 1
            weights[top], sums[top], errors[top] = w, s, e
            top += 1
    return top


@njit(cache=True, nogil=True)
def _scatter_levels(values, ids, stack, top):
    fitted = np.empty_like(values)
    start = 0
    for block in range(top):
        item = stack[block]
        stop = start + item["weight"]
        level = isotonic._level(values, start, stop, item["sum"], item["error"], 1.0, 0)
        for i in range(start, stop):
            fitted[ids[i]] = level
        start = stop
    return fitted


def _fit_ordered(keys, values, ids, primary, workers):
    stack = np.empty(len(ids), dtype=isotonic.STACK)
    if workers > 1:
        # Never split an equal-key run, even under primary ties, because
        # the projected lengths within that run must be sorted together.
        cuts = [0]
        for j in range(1, workers):
            mid = j * len(ids) // workers
            end = int(np.searchsorted(keys, keys[mid]))
            if end > cuts[-1]:
                cuts.append(end)
        if len(cuts) > 1:
            ranges = list(zip(cuts, [*cuts[1:], len(ids)], strict=True))
            sizes = _parallel(
                cpu_pool(workers),
                _local_pool,
                (keys, values, ids, primary, stack),
                ranges,
            )
            if all(sizes):
                top = _join_pools(stack, np.asarray(cuts), np.asarray(sizes))
                return _scatter_levels(values, ids, stack, top)
            # An already feasible interval has no stack. Recover the exact
            # zero-residual shortcut on the whole pre-sorted vector.
            return _project(keys, values, ids, primary, stack)
    if primary:
        _sort_with_ids(keys, values, ids)
    return _project(keys, values, ids, primary, stack)


def _fit_levels(runner, order, v):
    import torch

    primary = runner._metrics[0].params["ties"] == "primary"
    with torch.no_grad():
        ids = order.indices
        values = pair_ranks.gather(v.detach().cpu().double().numpy(), ids)
        if primary:
            ids = ids.copy()
        workers = min(4, torch.get_num_threads(), max(1, len(ids) // 32768))
        levels = _fit_ordered(order.sorted_ranks, values, ids, primary, workers)
        fit = torch.as_tensor(levels, device=v.device, dtype=v.dtype)
    return fit


def nm_stress_loss(runner, emb, unit):
    import torch

    order = _checked_order(runner)
    v = _lengths(emb, unit)
    fit = _fit_levels(runner, order, v)
    # The squared distance to the constraint set has derivative 2(v-fit).
    # Detach the projection only. The denominator varies with the coordinates.
    residual = v - fit
    # Use PyTorch reductions for both sums. Some BLAS dot implementations
    # accumulate a long sequence of identical small residuals serially.
    loss = residual.square().sum() / v.square().sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-metric stress exceeds the tensor range")
    return loss
