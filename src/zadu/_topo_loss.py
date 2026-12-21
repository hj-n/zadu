"""First-order squared Topographic Product on the current ordering."""

import numpy as np
from numba import njit
from scipy.spatial.distance import pdist, squareform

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


def topo_loss(runner, emb, history=None):
    import torch

    from ._rank_loss import _first_order

    k = runner._metrics[0].params["k"]
    weights, logs = _target(runner, k)
    original = runner.orig_knn_indices[:, :k]
    y = np.ascontiguousarray(emb.detach().cpu().double().numpy())
    projected = knn(y, k)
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
