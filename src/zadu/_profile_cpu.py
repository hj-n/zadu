"""Linear workspace for TopoAE, density KL and Chazal profiles."""

import math

import numpy as np
from numba import njit

from ._pair_cpu import attach, blocks, scaled


@njit(cache=True, nogil=True)
def _geometry(y, cuts, start, step):
    """Find the squared diameter and optionally the Chazal cutoff for every row."""
    n = len(y)
    maximum = -1.0
    row = np.empty(n, dtype=y.dtype)
    k, part, total = cuts
    radii = np.zeros((n, 3))
    for i in range(start, n, step):
        for j in range(0 if total else i + 1, n):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            d = dx * dx + dy * dy
            if total:
                row[j] = d
            maximum = max(maximum, d)
        if total:
            index = k + int(part > 0) - 1
            boundary = np.partition(row, index)[index]
            inside = tied = 0
            energy = 0.0
            for value in row:
                if value < boundary:
                    energy += value
                    inside += 1
                elif value == boundary:
                    tied += 1
            left = (k - inside) + part
            radii[i, 0] = math.sqrt((energy + left * boundary) / total)
            radii[i, 1] = boundary
            radii[i, 2] = left / tied
    return maximum, radii


@njit(cache=True, nogil=True)
def _density(y, width, start, step):
    n = len(y)
    rows = np.zeros(n)
    for i in range(start, n - 1, step):
        for j in range(i + 1, n):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            w = math.exp(-(dx * dx + dy * dy) / width)
            rows[i] += w
            rows[j] += w
    return rows


@njit(cache=True, nogil=True)
def _vjp(y, upstream, d2, width, radii, total, start, step):
    n = len(y)
    grad = np.zeros((n, 2))
    diameter = np.zeros_like(grad)
    count = 0
    radial = 0.0
    for i in range(start, n, step):
        if total and radii[i, 0] == 0:
            continue
        for j in range(0 if total else i + 1, n):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            d = dx * dx + dy * dy
            if d == d2 and j > i:
                count += 1
                diameter[i, 0] += dx
                diameter[i, 1] += dy
                diameter[j, 0] -= dx
                diameter[j, 1] -= dy
            if total:
                if d > radii[i, 1]:
                    continue
                share = radii[i, 2] if d == radii[i, 1] else 1.0
                weight = upstream[i] * share / (total * radii[i, 0])
            else:
                weight = -2 * (upstream[i] + upstream[j]) * math.exp(-d / width) / width
            radial += weight * d
            grad[i, 0] += weight * dx
            grad[i, 1] += weight * dy
            grad[j, 0] -= weight * dx
            grad[j, 1] -= weight * dy
    return grad, radial, diameter, count


def profile(emb, unit, reference, *, sigma=None, cuts=(0, 0.0, 0.0)):
    import torch

    y = scaled(emb, unit)
    total = cuts[2]
    if y is None or (not total and not 1e-10 <= sigma <= 1e10):
        return reference(emb)
    parts = blocks(_geometry, y, cuts)
    d2 = max(a[0] for a in parts)
    if d2 < 1e-12:
        return reference(emb)
    radii = sum(a[1] for a in parts)
    width = d2 if total else sigma * d2
    if total:
        if np.any(radii[:, 0] < torch.finfo(emb.dtype).tiny ** 0.5):
            return reference(emb)
        values = radii[:, 0] / math.sqrt(d2)
    else:
        values = 1 + sum(blocks(_density, y, width))

    def pullback(points, upstream):
        # A second derivative can pass a lazily materialized zero vector.
        weights = upstream.contiguous().numpy(force=True).astype(np.float64, copy=False)
        if total:
            weights = weights / math.sqrt(d2)
        pieces = blocks(_vjp, y, weights, d2, width, radii, total)
        grad = sum(a[0] for a in pieces)
        diameter = sum(a[2] for a in pieces) / sum(a[3] for a in pieces)
        # Both profiles are scale invariant. Differentiating the diameter
        # removes the radial derivative, split evenly over all longest pairs.
        grad -= diameter * (sum(a[1] for a in pieces) / d2)
        return torch.from_numpy(grad / unit).to(points.dtype)

    return attach(emb, torch.from_numpy(values).to(emb.dtype), pullback, reference)
