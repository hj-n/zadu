"""Uncompressed local orthogonal fits and coordinate derivatives."""

import numpy as np


def reference(x, y, ids):
    """Use the original feature space and accumulate overlapping patch gradients."""
    total = 0.0
    gradient = np.zeros_like(y, dtype=np.float64)
    for indices in ids:
        a, b = (np.asarray(z[indices], dtype=float) for z in (x, y))
        a -= a.mean(axis=0)
        b -= b.mean(axis=0)
        energy = np.sum(a * a)
        u, s, vt = np.linalg.svd(a.T @ b, full_matrices=False)
        residual = a - b @ (u @ vt).T
        total += np.square(residual).sum() / energy
        active = s > s[0] * np.finfo(float).eps * max(a.shape[1], b.shape[1])
        g = 2 * (b - a @ u[:, active] @ vt[active]) / energy
        gradient[indices] += g - g.mean(axis=0)
    return total / len(ids), gradient / len(ids)
