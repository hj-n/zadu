"""Loop-based DB and explicit first derivatives for ordinary-scale test cases."""

import numpy as np


def reference(y, labels, p=2, q=1):
    y = np.asarray(y, dtype=np.float64)
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    k = len(groups)
    centers, scatter, radial = [], [], []
    for rows in groups:
        points = y[rows]
        offsets = points - points[0]
        mean = offsets.mean(axis=0)
        centers.append(points[0] + mean)
        residual = offsets - mean
        radii = np.linalg.norm(residual, axis=1)
        s = np.mean(radii**q) ** (1 / q)
        scatter.append(s)
        derivative = np.zeros_like(residual)
        nz = radii > 0
        if s:
            if q < 1 and not nz.all():
                raise ValueError("Singular radius")
            weight = (radii[nz] / s) ** (q - 1) / len(rows)
            derivative[nz] = weight[:, None] * residual[nz] / radii[nz, None]
        radial.append(derivative - derivative.mean(axis=0))

    score = 0.0
    gradient = np.zeros_like(y)
    for i, rows in enumerate(groups):
        rivals = {}
        for j in range(k):
            if j != i:
                delta = centers[i] - centers[j]
                length = np.linalg.norm(delta, ord=p)
                if length == 0:
                    raise ValueError("Coincident class centers")
                rivals[j] = ((scatter[i] + scatter[j]) / length, delta, length)
        worst = max(v[0] for v in rivals.values())
        score += worst / k
        count = sum(v[0] == worst for v in rivals.values())
        for j, (ratio, delta, length) in rivals.items():
            if ratio != worst:
                continue
            weight = 1 / (k * count * length)
            norm_grad = np.sign(delta) * (np.abs(delta) / length) ** (p - 1)
            other = groups[j]
            gradient[rows] += weight * (radial[i] - ratio * norm_grad / len(rows))
            gradient[other] += weight * (radial[j] + ratio * norm_grad / len(other))
    return score, gradient
