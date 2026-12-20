"""Small independent pairwise reference for the CH scatter loss and gradient."""

import numpy as np
from scipy.spatial.distance import pdist


def reference(y, labels):
    """Use unordered pairs within each group and across the full sample."""
    y = np.asarray(y, dtype=np.float64)
    labels = np.asarray(labels)
    groups = np.unique(labels)
    total = pdist(y, "sqeuclidean").sum() / len(y)
    within = 0.0
    residuals = np.empty_like(y)
    for label in groups:
        rows = labels == label
        group = y[rows]
        within += pdist(group, "sqeuclidean").sum() / len(group)
        offsets = group - group[0]
        residuals[rows] = offsets - offsets.mean(axis=0)
    if within == 0:
        raise ValueError("Undefined CH")
    loss = within / total
    centered = y - y[0]
    centered -= centered.mean(axis=0)
    gradient = 2 * (residuals - loss * centered) / total
    return loss, gradient
