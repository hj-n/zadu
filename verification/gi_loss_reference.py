"""Small independent Euclidean oracle. Enumerate all faces for a convex quad."""

from itertools import combinations

import numpy as np
from scipy.special import expit


def quad(x, y, tau, floor=0.0):
    def area(a, b, c):
        u, v = b - a, c - a
        return (
            np.linalg.norm(np.cross(u, v))
            if len(u) == 3
            else abs(np.linalg.det([u, v]))
        )

    p, q = [], []
    for ids in combinations(range(4), 3):
        a, b, c = y[list(ids)]
        outsider = y[next(i for i in range(4) if i not in ids)]
        center = (
            np.linalg.solve(
                2 * np.array([b - a, c - a]), [(b - a) @ (b - a), (c - a) @ (c - a)]
            )
            + a
        )
        length = np.sqrt(
            sum((i - j) @ (i - j) for i, j in combinations([a, b, c], 2)) / 3
        )
        score = expit(
            (np.linalg.norm(outsider - center) - np.linalg.norm(a - center))
            / (tau * length)
        )
        p.append(score * area(*x[list(ids)]))
        q.append(score * area(a, b, c))
    p = np.array(p) / sum(p)
    q = np.array(q) / sum(q)
    w = np.maximum(p, q)
    return sum(
        weight * abs(a - b) / max(weight, floor)
        for weight, a, b in zip(w, p, q, strict=True)
        if weight
    ) / sum(w)
