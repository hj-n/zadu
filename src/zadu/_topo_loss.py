"""First-order squared Topographic Product on the current ordering."""

import numpy as np
from numba import njit
from scipy.spatial.distance import pdist, squareform

from ._pair_cpu import cpu_pool, row_blocks
from .backends import NumpyResourceProvider
from .kernels import ranking, topographic
from .measures.utils.knn import knn

_LOG_CACHE_BYTES = 64 * 1024**2


def _target(runner, k):
    cached = getattr(runner, "_topo_target", None)
    if cached is not None:
        return cached
    x = runner.orig
    n = len(x)
    # A full prefix is constant: omit its derivative but keep k in
    # the denominator. The factor 2 from squaring cancels the 1/2.
    reciprocal = 1.0 / np.arange(1, k + 1, dtype=np.float64)
    if k == n - 1:
        reciprocal[-1] = 0.0
    weights = np.cumsum(reciprocal[::-1])[::-1] / (n * k)
    logs = None
    if (
        not runner.geodesic
        and n * n * 8 <= _LOG_CACHE_BYTES
        and ranking._guard(x) is not None
    ):
        # Projected IDs change each step. Cache the original lengths at
        # all potential IDs when affordable, otherwise gather by block.
        squares = pdist(x, "sqeuclidean")
        logs = squareform(0.5 * topographic._logs(squares, "original"))
    runner._topo_target = (weights, logs)
    return weights, logs


@njit(cache=True, nogil=True)
def _add_edge(gradient, y, i, j, weight):
    # Differentiate log distance. Normalize each edge separately to
    # avoid overflow or underflow in its squared length.
    scale = 0.0
    for d in range(y.shape[1]):
        scale = max(scale, abs(y[i, d] - y[j, d]))
    factor = 0.5 if np.isinf(scale) else 1.0
    if factor != 1.0:
        scale = 0.0
        for d in range(y.shape[1]):
            scale = max(scale, abs(factor * y[i, d] - factor * y[j, d]))
    square = 0.0
    for d in range(y.shape[1]):
        component = (factor * y[i, d] - factor * y[j, d]) / scale
        square += component * component
    coeff = (weight / square) * factor / scale
    for d in range(y.shape[1]):
        change = coeff * ((factor * y[i, d] - factor * y[j, d]) / scale)
        gradient[i, d] += change
        gradient[j, d] -= change


@njit(cache=True, nogil=True)
def _gradient(y, original, projected, weights):
    gradient = np.zeros_like(y)
    for i in range(len(y)):
        for r in range(len(weights)):
            a, b = original[i, r], projected[i, r]
            if a != b and weights[r] != 0:
                _add_edge(gradient, y, i, b, weights[r])
                _add_edge(gradient, y, i, a, -weights[r])
    return gradient


@njit(cache=True, nogil=True)
def _sweep(points, order, axis, guard, ids, uncertain, start, stop):
    """Prune only beyond a certified coordinate lower bound."""
    n, k = ids.shape
    best = np.empty(k + 1)
    for position in range(start, stop):
        i = order[position]
        best.fill(np.inf)
        for step in (-1, 1):
            t = position + step
            while 0 <= t < n:
                j = order[t]
                dx = points[i, axis] - points[j, axis]
                if dx * dx > best[k - 1] * guard:
                    break
                dy = points[i, 1 - axis] - points[j, 1 - axis]
                value = dx * dx + dy * dy
                if value < best[k]:
                    slot = k
                    while slot > 0 and value < best[slot - 1]:
                        best[slot] = best[slot - 1]
                        if slot < k:
                            ids[i, slot] = ids[i, slot - 1]
                        slot -= 1
                    best[slot] = value
                    if slot < k:
                        ids[i, slot] = j
                t += step
        for r in range(k):
            if best[r] * guard >= best[r + 1]:
                uncertain[i] = True
                break


def _neighbors(y, k, threads):
    n = len(y)
    if y.shape[1] != 2 or not 1 <= k <= 32 or n < 64 or k * 4 >= n:
        return knn(y, k)
    guard = ranking._guard(y)
    if guard is None:
        return knn(y, k)
    axis = int(np.argmax(np.ptp(y, axis=0)))
    order = np.argsort(y[:, axis], kind="stable")
    ids = np.zeros((n, k), dtype=np.int32)
    uncertain = np.zeros(n, dtype=np.bool_)
    workers = min(4, threads, max(1, n // 384))
    row_blocks(
        cpu_pool(workers), workers, n, _sweep, y, order, axis, guard, ids, uncertain
    )
    # Ties or overlapping error intervals use the evaluator's exact order.
    if uncertain.any():
        if uncertain.sum() > n // 16:
            return knn(y, k)
        stats = ranking.RankStats()
        for i in np.flatnonzero(uncertain):
            row = ranking.squared_block(y, i, i + 1)[0]
            ids[i] = ranking._order(y, i, row, k, guard, stats).indices[:k]
    return ids


@njit(cache=True, nogil=True)
def _log_differences(y, a, b, start):
    result = np.empty(a.shape, dtype=np.float64)
    for i in range(len(a)):
        for r in range(a.shape[1]):
            left, right = a[i, r], b[i, r]
            ax = y[start + i, 0] - y[left, 0]
            ay = y[start + i, 1] - y[left, 1]
            bx = y[start + i, 0] - y[right, 0]
            by = y[start + i, 1] - y[right, 1]
            u, v = ax * ax + ay * ay, bx * bx + by * by
            if u == 0 or v == 0:
                raise ValueError(
                    "Topographic Product is undefined for zero-distance embedded-space neighbors (coincident points)"
                )
            result[i, r] = 0.5 * (np.log(v) - np.log(u))
    return result


def topo_loss(runner, emb, history=None):
    import torch

    from ._rank_loss import _first_order

    k = runner._metrics[0].params["k"]
    weights, logs = _target(runner, k)
    original = runner.orig_knn_indices[:, :k]
    y = np.ascontiguousarray(emb.detach().cpu().double().numpy())
    projected = _neighbors(y, k, torch.get_num_threads())
    if logs is None:
        xdiff = topographic._differences(
            runner.orig,
            "original",
            None,
            NumpyResourceProvider.selected_distances if runner.geodesic else None,
            k,
        )
        width = max(runner.orig.shape[1], y.shape[1])
    else:

        def xdiff(a, b, start):
            rows = np.arange(start, start + len(a))[:, None]
            return logs[rows, b] - logs[rows, a]

        width = y.shape[1]
    if y.shape[1] == 2 and k <= 32 and ranking._guard(y) is not None:

        def ydiff(a, b, start):
            return _log_differences(y, a, b, start)

    else:
        ydiff = topographic._differences(y, "embedded", None, None, k)
    block_rows = max(1, ranking.DEFAULT_WORK_BYTES // (16 * k * (width + 5)))
    score = float(
        topographic.prefix_scores(original, projected, block_rows, xdiff, ydiff)[-1]
    )
    if history is not None:
        history.setdefault("topographic_product", []).append(score)
    gradient = None
    if torch.is_grad_enabled() and emb.requires_grad:
        gradient = _gradient(y, original, projected, score * weights)
    return _first_order(emb, "Topographic Product", score * score, gradient)
