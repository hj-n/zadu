"""Small direct oracle for every prefix, with exact ordering of binary inputs."""

from fractions import Fraction
from math import fsum, log

import numpy as np


def _squared(points):
    exact = [[Fraction(float(v)) for v in row] for row in points]
    return [
        [sum((p - q) ** 2 for p, q in zip(a, b, strict=True)) for b in exact]
        for a in exact
    ]


def prefixes(x, y, k):
    n = len(x)
    k = n - 1 if k is None else k
    result = np.empty((n, k))
    for i, (u, v) in enumerate(zip(_squared(x), _squared(y), strict=True)):
        ids = [j for j in range(n) if j != i]
        a = sorted(ids, key=u.__getitem__)
        b = sorted(ids, key=v.__getitem__)
        product = Fraction(1)
        for t in range(k):
            product *= (u[b[t]] * v[b[t]]) / (u[a[t]] * v[a[t]])
            result[i, t] = (log(product.numerator) - log(product.denominator)) / (
                4 * (t + 1)
            )
    return result


def score(x, y, k):
    values = prefixes(x, y, k)
    return fsum(values.ravel()) / values.size
