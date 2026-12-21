"""Independent fixed-label Silhouette and derivative of 1 - Silhouette."""

import numpy as np
from scipy.spatial.distance import cdist


def reference(y, labels):
    """Compute each class mean separately and differentiate directed edges."""
    n = len(y)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    distance = cdist(y, y)
    means = np.column_stack([distance[:, ids].mean(axis=1) for ids in groups])
    a = np.zeros(n)
    for j, ids in enumerate(groups):
        if len(ids) > 1:
            a[ids] = distance[np.ix_(ids, ids)].sum(axis=1) / (len(ids) - 1)
        means[ids, j] = np.inf
    b = means.min(axis=1)
    tied = means == b[:, None]
    denom = np.maximum(a, b)
    rows = np.zeros(n)
    partial = np.zeros_like(distance)
    for ids in groups:
        if len(ids) == 1:
            continue
        for i in ids:
            if denom[i] == 0:
                continue
            rows[i] = (b[i] - a[i]) / denom[i]
            factor = 1 / (n * denom[i] ** 2)
            partial[i, ids] = factor * b[i] / (len(ids) - 1)
            rivals = np.flatnonzero(tied[i])
            for rival in rivals:
                members = groups[rival]
                partial[i, members] = -factor * a[i] / (len(rivals) * len(members))
    edges = np.divide(
        partial + partial.T, distance, out=np.zeros_like(distance), where=distance > 0
    )
    gradient = np.array([w @ (point - y) for w, point in zip(edges, y, strict=True)])
    return rows.mean(), gradient
