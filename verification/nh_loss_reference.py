"""Dense reference. Sum same-class membership using independent scalar roots."""

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from scipy.special import expit


def reference(y, label, k, tau):
    n = len(y)
    same = np.equal.outer(label, label)
    np.fill_diagonal(same, False)
    if k == n - 1:
        return 1 - same.sum() / (n * k)
    distances = cdist(y, y)
    hits = 0.0
    for i, d in enumerate(distances):
        z = d / np.sqrt(np.sum(d**2) / (n - 1))
        z[i] = np.inf
        cutoff = brentq(
            lambda t, z=z: expit((t - z) / tau).sum() - k,
            -45 * tau,
            np.sqrt(n - 1) + 45 * tau,
            xtol=1e-14,
        )
        hits += expit((cutoff - z[same[i]]) / tau).sum()
    return 1 - hits / (n * k)
