"""Linear-space first derivatives for two-dimensional fixed-label losses."""

import math

import numpy as np
from numba import njit

from ._pair_cpu import attach, blocks, scaled


@njit(cache=True, nogil=True)
def _silhouette(y, ids, counts, order, offsets, start, step):
    n = len(y)
    grad = np.zeros_like(y)
    distances = np.empty(n)
    sums = np.empty(len(counts))
    loss = 0.0
    for i in range(start, n, step):
        own = ids[i]
        if counts[own] == 1:
            loss += 1.0
            continue
        x, z = y[i, 0], y[i, 1]
        for j in range(n):
            dx = x - y[j, 0]
            dz = z - y[j, 1]
            distances[j] = math.sqrt(dx * dx + dz * dz)
        sums.fill(0.0)
        for j in range(n):
            sums[ids[j]] += distances[j]
        a = sums[own] / (counts[own] - 1)
        b, second, rival = np.inf, np.inf, -1
        for c in range(len(counts)):
            if c != own:
                mean = sums[c] / counts[c]
                if mean < b:
                    second, b, rival = b, mean, c
                else:
                    second = min(second, mean)
        den = max(a, b)
        # Rebuild the graph for ties, including roundoff in the class sums.
        if den < 1e-100 or second - b <= n * 2e-15 * b:
            return np.nan, grad
        loss += 1.0 - (b - a) / den
        # Both branches of 1 - (b-a)/max(a,b) have these derivatives.
        da = (b / den) / den / (counts[own] - 1)
        db = -(a / den) / den / counts[rival]
        gx = gz = 0.0
        for c in (own, rival):
            weight = da if c == own else db
            for pos in range(offsets[c], offsets[c + 1]):
                j = order[pos]
                d = distances[j]
                if d > 0:
                    dx = weight * ((x - y[j, 0]) / d)
                    dz = weight * ((z - y[j, 1]) / d)
                    gx += dx
                    gz += dz
                    grad[j, 0] -= dx
                    grad[j, 1] -= dz
        grad[i, 0] += gx
        grad[i, 1] += gz
    return loss, grad


@njit(cache=True, nogil=True)
def _dsc(y, ids, counts, first, tau):
    n, k = len(y), len(counts)
    grad = np.zeros_like(y)
    means = np.zeros((k, 2))
    changes = np.zeros_like(means)
    # Anchor within each class before summing. The offsets and the
    # differences of anchors avoid rounding away small translated clusters.
    for i in range(n):
        c = ids[i]
        for t in range(2):
            means[c, t] += y[i, t] - y[first[c], t]
    for c in range(k):
        for t in range(2):
            means[c, t] /= counts[c]
    center = np.zeros(2)
    for c in range(k):
        for t in range(2):
            center[t] += (y[first[c], t] - y[0, t] + means[c, t]) * counts[c] / n
    scale = 0.0
    for i in range(n):
        for t in range(2):
            delta = y[i, t] - y[0, t] - center[t]
            scale += delta * delta
    scale /= n
    if scale < 1e-50:
        return np.nan, grad
    loss = radial = 0.0
    for i in range(n):
        own = ids[i]
        a = 0.0
        b, second, rival = np.inf, np.inf, -1
        for c in range(k):
            dx = y[i, 0] - y[first[c], 0] - means[c, 0]
            dz = y[i, 1] - y[first[c], 1] - means[c, 1]
            sq = dx * dx + dz * dz
            if c == own:
                a = sq
            elif sq < b:
                second, b, rival = b, sq, c
            else:
                second = min(second, sq)
        if second - b <= 2e-15 * n * (scale + b):
            return np.nan, grad
        diff = (a - b) / scale
        e = math.exp(-abs(diff / tau))
        p = (1.0 if diff >= 0 else e) / (1.0 + e)
        loss += p
        w = 2 * p * (1.0 - p) / (tau * scale)
        radial += w * diff
        for t in range(2):
            u = w * (y[i, t] - y[first[own], t] - means[own, t])
            v = w * (y[i, t] - y[first[rival], t] - means[rival, t])
            grad[i, t] = u - v
            changes[own, t] -= u
            changes[rival, t] += v
    # Differentiate the two moving centers and the total scatter.
    for i in range(n):
        c = ids[i]
        for t in range(2):
            grad[i, t] += changes[c, t] / counts[c]
            grad[i, t] -= (radial / n) * (y[i, t] - y[0, t] - center[t])
    return loss, grad


def class_loss(emb, unit, partition, reference, tau=None):
    import torch

    if emb.dtype != torch.float64:
        return reference(emb)
    y = scaled(emb, unit)
    if y is None or np.any((np.abs(y) < 1e-100) & (y != 0)):
        return reference(emb)
    ids, counts, first = (t.numpy() for t in partition)
    if tau is None:
        order = np.argsort(ids, kind="stable")
        offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.intp)))
        parts = blocks(_silhouette, y, ids, counts, order, offsets)
        value = sum(v for v, _ in parts)
        gradient = sum(g for _, g in parts)
    elif 1e-4 <= tau <= 1e4:
        value, gradient = _dsc(y, ids, counts, first, tau)
    else:
        return reference(emb)
    if not math.isfinite(value):
        return reference(emb)
    gradient /= len(y) * unit
    return attach(
        emb, emb.new_tensor(value / len(y)), torch.from_numpy(gradient), reference
    )
