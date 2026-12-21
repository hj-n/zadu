"""Small independent soft-position oracle using scalar roots and assignment."""

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import expit


def reference(x, y, k, tau, normalization):
    n = len(x)
    ranks = np.arange(1, k + 1)
    cost = np.abs(ranks[:, None] - np.arange(1, n)) / ranks[:, None]
    if normalization == "paper":
        divisor = (abs(n + 1 - 2 * ranks) / ranks).sum()
    else:
        divisor = cost[linear_sum_assignment(cost, maximize=True)].sum()
    if not divisor:
        return np.zeros(2)
    loss = np.zeros(2)
    for i in range(n):
        js = np.delete(np.arange(n), i)
        order = np.argsort(np.linalg.norm(x[js] - x[i], axis=1), kind="stable")
        d = np.linalg.norm(y[js[order]] - y[i], axis=1)
        z = d / np.sqrt(np.mean(d**2))
        prefix = np.zeros((k + 1, n - 1))

        def mass(t, z=z):
            return expit((t - z) / tau)

        for r in ranks:
            if r == n - 1:
                prefix[r] = 1
            else:
                cutoff = brentq(
                    lambda t, r=r, mass=mass: mass(t).sum() - r,
                    z.min() - 45 * tau,
                    z.max() + 45 * tau,
                    xtol=1e-14,
                )
                prefix[r] = mass(cutoff)
        loss[0] += (np.diff(prefix, axis=0) * cost).sum()
        soft_rank = 0.5 + expit((z[:k, None] - z) / tau).sum(axis=1)
        loss[1] += (np.abs(soft_rank - ranks) / ranks).sum()
    return loss / (n * divisor)
