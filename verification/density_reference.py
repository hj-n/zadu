"""Independent density KL and L1 references and the derivative of diameter normalization."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import rel_entr


def masses(x, sigma=0.1):
    d = cdist(x, x)
    rows = np.exp(-((d / d.max()) ** 2) / sigma).sum(axis=1)
    return rows / rows.sum()


def density_reference(p, y, sigma=0.1, *, l1=False):
    """Differentiate the Gaussian row sums and the shared maximum separately."""
    if l1:
        # Use the same arithmetic for both sets of shares. Even a one-ulp
        # discrepancy between equivalent kernels can flip an L1 sign.
        d = cdist(y, y)
        squared = d**2
        maximum = squared.max()
        weights = np.exp(-((d / d.max()) ** 2) / sigma)
    else:
        squared = cdist(y, y, "sqeuclidean")
        maximum = squared.max()
        weights = np.exp(-squared / maximum / sigma)
    rows = weights.sum(axis=1)
    q = rows / rows.sum()
    # Partial derivative with respect to each directed squared distance.
    if l1:
        signs = np.sign(q - p)
        coefficient = (q @ signs - signs) / rows.sum()
        score = np.abs(q - p).sum()
    else:
        coefficient = (p - q) / rows
        score = rel_entr(p, q).sum()
    partial = coefficient[:, None] * weights / (maximum * sigma)
    # Split the maximum's derivative equally across the attaining entries.
    mask = squared == maximum
    partial[mask] -= (partial * squared).sum() / (maximum * mask.sum())
    diff = y[:, None, :] - y[None, :, :]
    grad = 2 * np.einsum("ij,ijk->ik", partial + partial.T, diff)
    return score, grad
