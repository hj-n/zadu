"""Planar Delaunay faces with exact predicates on the supplied binary values."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.spatial import Delaunay, QhullError


def integer_rows(rows):
    """Express a block in one power-of-two unit, without rounding differences."""
    ratios = [[v.as_integer_ratio() for v in row] for row in rows]
    scale = max((d for row in ratios for _, d in row), default=1)
    return [[n * (scale // d) for n, d in row] for row in ratios], scale


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _incircle(a, b, c, d):
    """Positive inside for counterclockwise abc, negative inside otherwise."""
    x, y = a[0] - d[0], a[1] - d[1]
    u, v = b[0] - d[0], b[1] - d[1]
    s, t = c[0] - d[0], c[1] - d[1]
    return (
        (x * x + y * y) * (u * t - v * s)
        + (u * u + v * v) * (s * y - t * x)
        + (s * s + t * t) * (x * v - y * u)
    )


def _sweep(points):
    # Each pop fills the wedge between successive convex hulls. Keeping
    # collinear boundary vertices prevents a long edge from skipping a row.
    faces, chains = [], []
    for sign in (1, -1):
        chain = []
        for i, p in enumerate(points):
            while (
                len(chain) >= 2
                and sign * _turn(points[chain[-2]], points[chain[-1]], p) < 0
            ):
                faces.append((chain[-2], chain.pop(), i))
            chain.append(i)
        chains.append(chain)
    return faces, chains[0][:-1] + chains[1][:0:-1]


def _seed(coords, points, fallback, hull):
    """Use Qhull only for a complete, positively oriented planar seed."""
    try:
        candidate = Delaunay(coords).simplices.tolist()
    except QhullError:
        return fallback
    if len(candidate) != len(fallback):
        return fallback
    # All internal directed edges cancel, leaving the exact convex boundary.
    edges = set()
    for a, b, c in candidate:
        if _turn(points[a], points[b], points[c]) <= 0:
            return fallback
        for i, j in ((a, b), (b, c), (c, a)):
            if (i, j) in edges:
                return fallback
            if (j, i) in edges:
                edges.remove((j, i))
            else:
                edges.add((i, j))
    if edges != set(zip(hull, hull[1:] + hull[:1], strict=True)):
        return fallback
    return candidate


def _legalize(points, seed):
    """Flip illegal diagonals. On an empty circle prefer its first vertex."""
    faces, opposite, pending = set(), {}, []

    def update(face, add):
        a, b, c = sorted(face)
        if add:
            faces.add((a, b, c))
        else:
            faces.remove((a, b, c))
        for i, j, k in ((a, b, c), (a, c, b), (b, c, a)):
            edge = i, j
            if add:
                ends = opposite.setdefault(edge, set())
                ends.add(k)
                if len(ends) == 2:
                    pending.append(edge)
            else:
                opposite[edge].remove(k)
                if not opposite[edge]:
                    del opposite[edge]

    for face in seed:
        update(face, True)
    while pending:
        i, j = pending.pop()
        ends = opposite.get((i, j))
        if not ends or len(ends) != 2:
            continue
        a, b = ends
        u, v = points[i], points[j]
        det = _incircle(u, v, points[a], points[b])
        # Vertex indices here are coordinate ranks, independent of row IDs.
        flip = (det > 0) == (_turn(u, v, points[a]) > 0) if det else min(a, b) < i
        if flip:
            update((i, j, a), False)
            update((i, j, b), False)
            update((a, b, i), True)
            update((a, b, j), True)
    return faces


def triangulate(embedded):
    """Return original row triples and their exact projected area shares."""
    coords, _ = integer_rows(embedded.tolist())
    ids = sorted(range(len(coords)), key=coords.__getitem__)
    points = [coords[i] for i in ids]
    if any(a == b for a, b in pairwise(points)):
        raise ValueError("Gap Index does not allow duplicate embedded points")
    fallback, hull = _sweep(points)
    if not fallback:
        raise ValueError(
            "Gap Index requires at least three non-collinear embedded points"
        )
    seed = _seed(embedded[ids], points, fallback, hull)
    faces = _legalize(points, seed)
    if len(faces) != 2 * len(ids) - 2 - len(hull) or len(
        {i for face in faces for i in face}
    ) != len(ids):
        raise ValueError("Gap Index needs a complete triangulation")
    triples = sorted(tuple(sorted(ids[i] for i in face)) for face in faces)
    areas = [abs(_turn(coords[i], coords[j], coords[k])) for i, j, k in triples]
    total = sum(areas)
    return np.asarray(triples, dtype=np.intp), np.array([a / total for a in areas])
