"""Small ND oracle using independent Brent solves and explicit shared counts."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def shared(x, k, tau, mode, distances=None):
    n = len(x)
    a = np.zeros((n, n))
    for i in range(n):
        js = np.delete(np.arange(n), i)
        if k == n - 1:
            a[i, js] = 1
            continue
        d = (
            np.linalg.norm(x[js] - x[i], axis=1)
            if distances is None
            else distances[i, js]
        )
        z = d / np.sqrt(np.mean(d**2))
        t = brentq(
            lambda t, z=z: expit((t - z) / tau).sum() - k,
            z.min() - 45 * tau,
            z.max() + 45 * tau,
            xtol=1e-14,
        )
        a[i, js] = expit((t - z) / tau)
    if mode == "undirected":
        a = 1 - (1 - a) * (1 - a.T)
    return np.array(
        [
            [
                sum(a[i, t] * a[j, t] for t in range(n)) if i != j else 0
                for j in range(n)
            ]
            for i in range(n)
        ]
    )


def energies(x, y, k, tau, mode, distances=None):
    d = (shared(x, k, tau, mode, distances) - shared(y, k, tau, mode)) / k
    return (np.sum(d[d > 0] ** 2), np.sum(d[d < 0] ** 2))
