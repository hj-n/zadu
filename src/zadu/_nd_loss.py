"""Soft shared-neighbor dissimilarity with matched original and projected graphs."""

import numpy as np
from numba import njit

from ._pair_cpu import cpu_pool, row_blocks
from ._rank_loss import (
    _accumulate_distances,
    _backprop_2d,
    _cutoff,
    _soft_top_k,
    _weighted_gradient,
)
from .backends import NumpyResourceProvider


@njit(cache=True)
def _lengths(y, i, row):
    if y.shape[1] == 2:
        for j in range(len(y)):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            row[j] = np.sqrt(dx * dx + dy * dy)
        return
    for j in range(len(y)):
        squared = 0.0
        for axis in range(y.shape[1]):
            delta = y[i, axis] - y[j, axis]
            squared += delta * delta
        row[j] = np.sqrt(squared)


@njit(cache=True, nogil=True)
def _forward_rows(points, precomputed, a, k, tau, start, stop):
    n = len(a)
    row, z, odds = np.empty(n), np.empty(n), np.empty(n)
    for i in range(start, stop):
        if precomputed:
            row[:] = points[i]
        else:
            _lengths(points, i, row)
        rms = np.sqrt((row @ row) / (n - 1))
        if not rms > 0:
            raise ValueError("ND is undefined for collapsed coordinates")
        for j in range(n):
            z[j] = row[j] / rms
        fast = z.max() < 300 * tau
        if fast:
            for j in range(n):
                odds[j] = np.exp(-z[j] / tau)
            odds[i] = 0.0
            if _cutoff(odds, k, k / odds.sum(), a[i]):
                continue
        part = np.partition(z, k)
        mid = (part[k] + part[k + 1 :].min()) / 2
        if fast:
            _soft_top_k(z, odds, k, i, tau, True, a[i], mid / tau)
        else:
            _soft_top_k(z - mid, odds, k, i, tau, False, a[i])


@njit(cache=True, nogil=True)
def _union(a, b, start, stop):
    # Avoid full-size temporaries for A + A.T - A*A.T.
    for i in range(start, stop):
        for j in range(len(a)):
            p, q = a[i, j], a[j, i]
            b[i, j] = p + q - p * q


@njit(cache=True, nogil=True)
def _backward_rows(y, a, upstream, tau, scale, union, start, stop):
    gradient = np.zeros_like(y)
    n = len(a)
    row, z, grad, cost = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    # Stage the transpose in small strips while both source rows are
    # contiguous. Avoid streaming a full transpose for each derivative.
    tile = np.empty((n, 16 if union else 0))
    for lo in range(start, stop, 16):
        hi = min(lo + 16, stop)
        if union:
            for j in range(n):
                for i in range(lo, hi):
                    tile[j, i - lo] = (
                        scale * upstream[i, j] + scale * upstream[j, i]
                    ) * (1.0 - a[j, i])
        for i in range(lo, hi):
            # Recompute one row instead of retaining a second distance matrix.
            _lengths(y, i, row)
            rms = np.sqrt((row @ row) / (n - 1))
            for j in range(n):
                z[j] = row[j] / rms
                grad[j] = 0.0
                cost[j] = tile[j, i - lo] if union else scale * upstream[i, j]
            _weighted_gradient(a[i], cost, tau, grad)
            if y.shape[1] == 2:
                _backprop_2d(y, i, row, rms, z, grad, gradient)
            else:
                _accumulate_distances(y, i, row, rms, z, grad, gradient)
    return gradient


def _adjacency(points, k, tau, union, pool, workers, precomputed=False):
    n = len(points)
    a = np.empty((n, n))
    row_blocks(pool, workers, n, _forward_rows, points, precomputed, a, k, tau)
    if not union:
        return a, a
    b = np.empty_like(a)
    row_blocks(pool, workers, n, _union, a, b)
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
        d = np.ascontiguousarray(x / unit)
    b = _adjacency(d, k, tau, union, pool, workers, runner.geodesic)[1]
    del d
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


@njit(cache=True, nogil=True, fastmath={"reassoc"})
def _sign_totals(target, delta, start, stop):
    pos = neg = 0.0
    for i in range(start, stop):
        delta[i, i] = 0.0
        for j in range(len(delta)):
            v = target[i, j] - delta[i, j]
            delta[i, j] = v
            pos += max(v, 0.0) ** 2
            neg += min(v, 0.0) ** 2
    return pos, neg


@njit(cache=True, nogil=True)
def _clip(delta, positive, start, stop):
    block = delta[start:stop]
    if positive:
        np.maximum(block, 0.0, block)
    else:
        np.minimum(block, 0.0, block)


def _active_residual(target, delta, pool, workers):
    totals = row_blocks(pool, workers, len(delta), _sign_totals, target, delta)
    pos, neg = np.sum(totals, axis=0)
    # A reduction in a different order must never choose the other
    # subgradient. Resolve ambiguous signs in the original serial order.
    peak = max(pos, neg)
    if abs(pos - neg) <= max(
        np.finfo(float).tiny, 4 * np.finfo(float).eps * delta.size * peak
    ):
        return _select_residual(delta)
    row_blocks(pool, workers, len(delta), _clip, delta, pos > neg)
    return peak


def nd_value_gradient(runner, y, k, tau, workers, need_grad):
    union = runner._metrics[0].params["graph_mode"] == "undirected"
    pool = cpu_pool(workers)
    target = _target(runner, k, tau, union, pool, workers)
    a, b = _adjacency(y, k, tau, union, pool, workers)
    residual = b @ b.T
    value = _active_residual(target, residual, pool, workers) / (k * k)
    if not need_grad or value == 0:
        return value, np.zeros_like(y)
    # R is the symmetric, unscaled active residual. Differentiate both
    # factors of B B^T, then undo the optional probabilistic union.
    upstream = residual @ b
    del b, residual
    gradient = sum(
        row_blocks(
            pool,
            workers,
            len(y),
            _backward_rows,
            y,
            a,
            upstream,
            tau,
            -4.0 / (k * k),
            union,
        )
    )
    return value, gradient
