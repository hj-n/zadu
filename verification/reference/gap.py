"""Integer in-circle predicates and matched Euclidean triangle areas."""

import itertools
import math
from fractions import Fraction as F


def sub(a, b):
    return tuple(i - j for i, j in zip(a, b, strict=True))


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def norm2(a):
    return sum(i * i for i in a)


def empty_circles(y):
    """Enumerate faces for small planar fixtures with Python integers."""
    result = []
    for t in itertools.combinations(range(len(y)), 3):
        a, b, c = (y[i] for i in t)
        orient = cross(sub(b, a), sub(c, a))
        if orient == 0:
            continue
        circle = list(t)
        empty = True
        for i, d in enumerate(y):
            if i in t:
                continue
            u, v, w = sub(a, d), sub(b, d), sub(c, d)
            det = (
                norm2(u) * cross(v, w) - norm2(v) * cross(u, w) + norm2(w) * cross(u, v)
            )
            if det == 0:
                circle.append(i)
            if det * orient > 0:
                empty = False
        if not empty:
            continue
        if len(circle) > 3:
            # A fan triangle contains the anchor and a polygon boundary edge.
            anchor = min(circle, key=y.__getitem__)
            if anchor not in t:
                continue
            u, v = (y[j] for j in t if j != anchor)
            sides = [cross(sub(v, u), sub(y[j], u)) for j in circle]
            if min(sides) < 0 < max(sides):
                continue
        result.append(t)
    return tuple(result)


def area2(x, t):
    """Twice the Euclidean area, from all 2 by 2 minors of the edge matrix."""
    a, b, c = (x[i] for i in t)
    u, v = sub(b, a), sub(c, a)
    if len(u) == 2:
        return abs(cross(u, v))
    return math.sqrt(
        sum(
            (u[i] * v[j] - u[j] * v[i]) ** 2
            for i, j in itertools.combinations(range(len(u)), 2)
        )
    )


def reference(x, y, faces, *, denominator_floor=0.0):
    if not math.isfinite(denominator_floor) or denominator_floor < 0:
        raise ValueError("denominator_floor must be finite and nonnegative")

    def shares(points):
        areas = [area2(points, t) for t in faces]
        total = sum(areas)
        if not total:
            raise ValueError("Undefined area shares")
        return [
            F(a, total) if isinstance(total, (int, F)) else a / total for a in areas
        ]

    p, q = shares(x), shares(y)
    w = list(map(max, p, q))
    h = [max(c, denominator_floor) for c in w]
    d = [(b - a) / c if c else 0 for a, b, c in zip(p, q, h, strict=True)]
    score = sum(abs(v) * c for v, c in zip(d, w, strict=True)) / sum(w)
    tv = sum(abs(a - b) for a, b in zip(p, q, strict=True)) / 2
    if denominator_floor == 0:
        close(score, 2 * tv / (1 + tv))
    else:
        numerator = sum(
            abs(a - b) * min(1, c / denominator_floor)
            for a, b, c in zip(p, q, w, strict=True)
        )
        close(score, numerator / (1 + tv))
    return score, dict(zip(faces, zip(p, q, d, strict=True), strict=True))


def close(x, y, tol=2e-12):
    assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), (x, y)
