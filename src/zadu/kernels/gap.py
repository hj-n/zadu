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
    return _incircle_xy(x, y, u, v, s, t)


def _incircle_xy(x, y, u, v, s, t):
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


def _legal_edges(coords, points, quads):
    """Certify strictly outside circles in bulk. Resolve close calls exactly."""
    # Nonzero coordinates on this range are multiples of 2**-212.
    # Thus degree-four terms stay normal (or zero), including differences.
    mant, exp = np.frexp(coords)
    if (
        coords.dtype != np.float64
        or exp.max() > 160
        or exp.min(where=mant != 0, initial=0) < -159
    ):
        uncertain = quads
    else:
        i, j, k, other = quads.T
        dx, dy = coords.T
        x, y = dx[i] - dx[other], dy[i] - dy[other]
        u, v = dx[j] - dx[other], dy[j] - dy[other]
        s, t = dx[k] - dx[other], dy[k] - dy[other]
        det = _incircle_xy(x, y, u, v, s, t)
        # Expand into 12 monomials. Each has at most 4 input differences,
        # 3 products and 4 additions along a path. Even allowing 16 binary64
        # unit roundoffs per monomial, 12 * 16 * 2**-53 < 2**-44.
        m = np.maximum.reduce([abs(z) for z in (x, y, u, v, s, t)])
        sq = m * m
        uncertain = quads[det >= -(sq * sq) * 2.0**-44]
    for i, j, k, other in uncertain.tolist():
        det = _incircle(points[i], points[j], points[k], points[other])
        if det > 0 or (det == 0 and min(k, other) < min(i, j)):
            return False
    return True


def _mesh_edges(triangles, n, hull):
    """Match opposite directed edges, retaining one quadruple per inner edge."""
    i, j, k = (
        triangles.ravel(),
        triangles[:, [1, 2, 0]].ravel(),
        triangles[:, [2, 0, 1]].ravel(),
    )
    keys = np.minimum(i, j) * n + np.maximum(i, j)
    order = np.argsort(keys)
    keys = keys[order]
    paired = keys[1:] == keys[:-1]
    if np.any(paired[1:] & paired[:-1]):
        return None
    unmatched = np.ones(len(keys), dtype=bool)
    unmatched[:-1] &= ~paired
    unmatched[1:] &= ~paired
    a = order[unmatched]
    boundary = set(zip(i[a].tolist(), j[a].tolist(), strict=True))
    if boundary != set(zip(hull, hull[1:] + hull[:1], strict=True)):
        return None
    a, b = order[:-1][paired], order[1:][paired]
    if np.any(i[a] != j[b]):
        return None
    return np.column_stack((i[a], j[a], k[a], k[b]))


def _faces(coords, points, fallback, hull):
    """Return faces and their exact doubled areas in coordinate order."""
    try:
        seed = Delaunay(coords).simplices
    except QhullError:
        seed = None
    if seed is not None and len(seed) == len(fallback):
        candidate = seed.tolist()
        areas = [_turn(points[a], points[b], points[c]) for a, b, c in candidate]
        if min(areas) > 0:
            quads = _mesh_edges(seed.astype(np.int64, copy=False), len(points), hull)
            if quads is not None:
                if _legal_edges(coords, points, quads):
                    return seed, areas
                fallback = candidate

    faces = list(_legalize(points, fallback))
    areas = [abs(_turn(points[a], points[b], points[c])) for a, b, c in faces]
    return np.asarray(faces, dtype=np.intp), areas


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


def _reuse(coords, points, hull, ids, previous):
    """Certify a previous row-index mesh against the current coordinates."""
    inverse = np.empty(len(ids), dtype=np.intp)
    inverse[ids] = np.arange(len(ids))
    faces = inverse[previous]
    areas = [_turn(points[a], points[b], points[c]) for a, b, c in faces.tolist()]
    if 0 in areas:
        return None
    # The stored triples are in row order. Restore CCW orientation and
    # check every oriented edge against the current exact convex hull.
    reverse = np.array([a < 0 for a in areas])
    faces[reverse] = faces[reverse, ::-1]
    quads = _mesh_edges(faces, len(ids), hull)
    if quads is None or not _legal_edges(coords, points, quads):
        return None
    areas = list(map(abs, areas))
    total = sum(areas)
    return previous, np.array([a / total for a in areas])


def triangulate(embedded, *, previous=None):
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
    ordered = embedded[ids]
    if previous is not None and len(previous) == len(fallback):
        reused = _reuse(ordered, points, hull, ids, previous)
        if reused is not None:
            return reused
    faces, areas = _faces(ordered, points, fallback, hull)
    if len(faces) != 2 * len(ids) - 2 - len(hull) or not np.all(
        np.bincount(faces.ravel(), minlength=len(ids))
    ):
        raise ValueError("Gap Index needs a complete triangulation")
    # Restore the public lexicographic row order without recomputing areas.
    triples = np.asarray(ids, dtype=np.intp)[faces]
    triples.sort(axis=1)
    order = np.lexsort(triples.T[::-1])
    total = sum(areas)
    shares = np.array([a / total for a in areas])
    return triples[order], shares[order]
