"""Soft shared-neighbor dissimilarity with matched original and projected graphs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy.spatial.distance import pdist, squareform

from ._rank_loss import _accumulate_distances, _soft_top_k, _top_k_gradient
from .backends import NumpyResourceProvider


@njit(cache=True, nogil=True)
def _forward_rows(distances, a, k, tau, start, stop):
    n = len(a)
    for i in range(start, stop):
        row = distances[i]
        rms = np.sqrt((row @ row) / (n - 1))
        if not rms > 0:
            raise ValueError("ND is undefined for collapsed coordinates")
        z = row / rms
        part = np.partition(z, k)
        z -= (part[k] + part[k + 1 :].min()) / 2
        fast = np.abs(z).max() < 300 * tau
        odds = np.exp(-z / tau) if fast else np.zeros(n)
        _soft_top_k(z, odds, k, i, tau, fast, a[i])


@njit(cache=True, nogil=True)
def _backward_rows(y, distances, a, upstream, tau, start, stop):
    gradient = np.zeros_like(y)
    n = len(a)
    for i in range(start, stop):
        row = distances[i]
        rms = np.sqrt((row @ row) / (n - 1))
        grad = np.zeros(n)
        _top_k_gradient(a[i], upstream[i], tau, grad)
        _accumulate_distances(y, i, row, rms, row / rms, grad, gradient)
    return gradient


def _blocks(pool, workers, n, fn, *args):
    if pool is None:
        return [fn(*args, 0, n)]
    tasks = [
        pool.submit(fn, *args, i * n // workers, (i + 1) * n // workers)
        for i in range(workers)
    ]
    return [task.result() for task in tasks]


def _adjacency(d, k, tau, union, pool, workers):
    a = np.zeros_like(d)
    _blocks(pool, workers, len(a), _forward_rows, d, a, k, tau)
    # This form retains very small weights when both directions are weak.
    b = a + a.T - a * a.T if union else a
    return a, b


def _target(runner, k, tau, union, pool, workers):
    key = k, tau, union, runner.geodesic
    cached = getattr(runner, "_nd_target", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    x = np.asarray(runner.orig, dtype=np.float64)
    if runner.geodesic:
        d = NumpyResourceProvider.pairwise_geodesic_distance_matrix(x)
    else:
        lo, hi = x.min(axis=0), x.max(axis=0)
        peak = np.where(lo != hi, np.maximum(abs(lo), abs(hi)), 0.0).max()
        if not peak:
            raise ValueError("ND is undefined for a collapsed original space")
        unit = np.ldexp(1.0, np.frexp(peak)[1] - 1)
        if unit < 1:
            x = np.where(lo == hi, 0.0, x)
        d = squareform(pdist(x / unit))
    _, b = _adjacency(d, k, tau, union, pool, workers)
    target = b @ b.T
    np.fill_diagonal(target, 0)
    # Replace the previous temperature instead of accumulating dense matrices.
    runner._nd_target = (key, target)
    return target


@njit(cache=True, nogil=True)
def _select_residual(delta):
    """Keep the active sign in-place. Average the two derivatives at a tie."""
    pos, neg = 0.0, 0.0
    for v in delta.flat:
        if v > 0:
            pos += v * v
        else:
            neg += v * v
    if pos == neg:
        delta *= 0.5
    elif pos > neg:
        np.maximum(delta, 0.0, delta)
    else:
        np.minimum(delta, 0.0, delta)
    return max(pos, neg)


def nd_value_gradient(runner, y, k, tau, workers, need_grad):
    union = runner._metrics[0].params["graph_mode"] == "undirected"
    with ThreadPoolExecutor(workers) as executor:
        pool = executor if workers > 1 else None
        target = _target(runner, k, tau, union, pool, workers)
        distances = squareform(pdist(y))
        a, b = _adjacency(distances, k, tau, union, pool, workers)
        residual = b @ b.T
        np.fill_diagonal(residual, 0)
        np.subtract(target, residual, out=residual)
        value = _select_residual(residual) / (k * k)
        if not need_grad or value == 0:
            return value, np.zeros_like(y)
        # R is the symmetric, unscaled active residual. Differentiate both
        # factors of B B^T, then undo the optional probabilistic union.
        upstream = residual @ b
        upstream *= -4.0 / (k * k)
        if union:
            upstream = (upstream + upstream.T) * (1.0 - a.T)
        gradient = sum(
            _blocks(
                pool, workers, len(y), _backward_rows, y, distances, a, upstream, tau
            )
        )
        return value, gradient
