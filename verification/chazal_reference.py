"""Dense independent Chazal reference for ordinary-scale Euclidean inputs."""

from decimal import Decimal

import numpy as np
from scipy.spatial.distance import cdist


def _prefix(squared, mass):
    total = Decimal(str(mass)) * len(squared)
    k = int(total)
    part = float(total - k)
    ordered = np.sort(squared, axis=1)
    energy = ordered[:, :k].sum(axis=1) + part * ordered[:, k]
    return np.sqrt(energy / float(total) / squared.max()), ordered[:, k], k, part


def profile(x, mass):
    return _prefix(cdist(x, x, "sqeuclidean"), mass)[0]


def reference(target, y, mass):
    """Sort every row for values, then differentiate each directed edge."""
    s = cdist(y, y, "sqeuclidean")
    q, boundary, k, part = _prefix(s, mass)
    d2 = s.max()
    partial = np.zeros_like(s)
    for i, row in enumerate(s):
        if q[i] == 0:
            continue
        inside = row < boundary[i]
        tied = row == boundary[i]
        partial[i, inside] = 1
        partial[i, tied] = (k - inside.sum() + part) / tied.sum()
        partial[i] *= np.sign(q[i] - target[i]) / (2 * len(y) * (k + part) * d2 * q[i])
    far = s == d2
    partial[far] -= (partial * s).sum() / (d2 * far.sum())
    grad = np.zeros_like(y)
    for i, row in enumerate(partial + partial.T):
        grad[i] = 2 * row @ (y[i] - y)
    return np.abs(q - target).mean(), grad
