"""First-order squared Kruskal Stress-1 with a fixed original order."""

import numpy as np
from numba import njit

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
    fitted = np.empty_like(values)
    if not top:
        for i in range(len(ids)):
            fitted[ids[i]] = values[i]
        return fitted
    start = 0
    for block in range(top):
        stop = start + weights[block]
        level = isotonic._level(values, start, stop, sums[block], errors[block], 1.0, 0)
        for i in range(start, stop):
            fitted[ids[i]] = level
        start = stop
    return fitted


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


def nm_stress_loss(runner, emb, unit):
    import torch

    order = runner._resource_cache.original_pair_order()
    if order is None:
        raise NotImplementedError(
            "Non-metric stress optimization requires an in-memory pair order"
        )
    if order.max_distance <= 0:
        raise ValueError(
            "Non-metric stress is undefined when all original distances are zero"
        )
    v = _lengths(emb, unit)
    primary = runner._metrics[0].params["ties"] == "primary"
    with torch.no_grad():
        ids = order.indices
        values = pair_ranks.gather(v.detach().cpu().double().numpy(), ids)
        if primary:
            ids = ids.copy()
            _sort_with_ids(order.sorted_ranks, values, ids)
        stack = np.empty(len(ids), dtype=isotonic.STACK)
        levels = _project(order.sorted_ranks, values, ids, primary, stack)
        fit = torch.as_tensor(levels, device=v.device, dtype=v.dtype)
    # The squared distance to the constraint set has derivative 2(v-fit).
    # Detach the projection only. The denominator varies with the coordinates.
    residual = v - fit
    loss = torch.dot(residual, residual) / torch.dot(v, v)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-metric stress exceeds the tensor range")
    return loss
