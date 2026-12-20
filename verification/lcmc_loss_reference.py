"""Dense LCMC oracle based on missing mass and a scalar root per row."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def reference(x, y, k, temperature):
    n = len(x)
    if k == n - 1:
        return 0.0
    total = 0.0
    for i in range(n):
        js = np.delete(np.arange(n), i)
        dist = np.linalg.norm(x[js] - x[i], axis=1)
        orig = np.argsort(dist, kind="stable")[:k]
        d = np.linalg.norm(y[js] - y[i], axis=1)
        z = d / np.sqrt(np.mean(d * d))
        t = brentq(
            lambda t, z=z: expit((t - z) / temperature).sum() - k,
            z.min() - 45 * temperature,
            z.max() + 45 * temperature,
            xtol=1e-14,
        )
        total += expit((z[orig] - t) / temperature).sum()
    return total / (n * k)
