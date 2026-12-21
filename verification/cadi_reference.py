"""Independent CADI derivative on explicit triples, with a vectorized scatter."""

from itertools import combinations

import numpy as np


def population(labels):
    return np.array(
        [
            (i, j, k)
            for i, a in enumerate(labels)
            for j, k in combinations(range(len(labels)), 2)
            if a != labels[j] == labels[k]
        ]
    )


def reference(x, y, triples, *, paper=False, legacy=False):
    """Return the value and the derivative with respect to every coordinate."""
    gradient = np.zeros_like(y, dtype=float)
    total = 0.0
    weight = (1.0 if paper else 0.25) / len(triples)

    def rays(z, i, j, k):
        a, b = z[j] - z[i], z[k] - z[i]
        r = np.linalg.norm(a, axis=1, keepdims=True)
        s = np.linalg.norm(b, axis=1, keepdims=True)
        u = a / np.where(r == 0, 1, r)
        v = b / np.where(s == 0, 1, s)
        cosine = np.sum(u * v, axis=1, keepdims=True)
        return u, v, r, s, np.where((r == 0) | (s == 0), 0 if legacy else 1, cosine)

    for start in range(0, len(triples), 512):
        i, j, k = triples[start : start + 512].T

        u, v, r, s, cosine = rays(y, i, j, k)
        if np.any((r == 0) | (s == 0)):
            raise ValueError("Undefined projected angle")
        diff = cosine - rays(x, i, j, k)[-1]
        total += np.square(diff).sum()
        gj = (2 * weight * diff / r) * (v - cosine * u)
        gk = (2 * weight * diff / s) * (u - cosine * v)
        for rows, contribution in ((j, gj), (k, gk), (i, -gj - gk)):
            np.add.at(gradient, rows, contribution)
    return total * weight, gradient
