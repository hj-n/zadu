"""Small dense T&C surrogate oracle, independent of production rank kernels."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def reference(x, y, k, temperature, ties="expected", labels=None):
    n = len(y)
    total = np.zeros(2)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        dx = np.linalg.norm(x[others] - x[i], axis=1)
        order = np.argsort(dx, kind="stable")
        ranks = np.arange(1, n)
        membership = (ranks <= k).astype(float)
        penalty = np.maximum(0.0, ranks - k)
        if ties == "expected":
            for value in np.unique(dx):
                same = dx[order] == value
                membership[same] = membership[same].mean()
                penalty[same] = penalty[same].mean()
        dy = np.linalg.norm(y[others[order]] - y[i], axis=1)
        z = dy / np.sqrt(np.mean(dy**2))
        cutoff = brentq(
            lambda t, z=z: expit((t - z) / temperature).sum() - k,
            z.min() - 50 * temperature,
            z.max() + 50 * temperature,
            xtol=1e-14,
        )
        soft = expit((cutoff - z) / temperature)
        rank = 0.5 + expit((z[:, None] - z[None, :]) / temperature).sum(axis=1)
        if labels is not None:
            # All candidates enter the threshold and ranks before masking.
            same_class = np.asarray(labels)[others[order]] == labels[i]
            penalty[same_class] = 0
            membership[~same_class] = 0
        total += [penalty @ soft, membership @ np.maximum(rank - k, 0)]
    return total / (n * sum(max(0, r - k) for r in range(n - k, n)))
