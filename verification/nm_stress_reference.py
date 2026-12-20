"""Independent weighted monotone fit and pairwise chain rule."""

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.isotonic import isotonic_regression


def reference(x, y, ties):
    u, v = pdist(x), pdist(y)
    ids = np.lexsort((v, u))
    levels = np.empty_like(v)
    if ties == "secondary":
        starts = np.r_[0, np.flatnonzero(np.diff(u[ids])) + 1]
        sizes = np.diff(np.r_[starts, len(ids)])
        means = np.add.reduceat(v[ids], starts) / sizes
        levels[ids] = isotonic_regression(means, sample_weight=sizes).repeat(sizes)
    else:
        levels[ids] = isotonic_regression(v[ids])
    residual = v - levels
    energy = v @ v
    loss = (residual @ residual) / energy
    dv = 2 * (residual - loss * v) / energy
    gradient = np.zeros_like(y, dtype=np.float64)
    start = 0
    for i in range(len(y) - 1):
        block = slice(start, start + len(y) - i - 1)
        factors = np.divide(
            dv[block], v[block], out=np.zeros_like(v[block]), where=v[block] > 0
        )
        delta = (y[i] - y[i + 1 :]) * factors[:, None]
        gradient[i] += delta.sum(axis=0)
        gradient[i + 1 :] -= delta
        start = block.stop
    return loss, gradient
