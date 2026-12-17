"""Nearest-centroid comparisons for binary64 coordinates.

Enclose each arithmetic operation by rounding outwards. A common power of
two keeps sums and squares finite. Include scaling itself in the enclosure
because it can underflow. Only compare exact fractions when multiple
centroids could be nearest. No numerical tolerance defines a tie.
"""

from fractions import Fraction

import numpy as np

from zadu.measures.utils.vectorized import iter_row_blocks


def _sum_bound(values, direction):
    """Pairwise reduction along the first axis with outward rounding."""
    while len(values) > 1:
        stop = len(values) // 2 * 2
        pairs = np.nextafter(values[:stop:2] + values[1:stop:2], direction)
        if stop < len(values):
            pairs = np.concatenate((pairs, values[-1:]))
        values = pairs
    return values[0]


def _bounds(points, groups, direction):
    edge = np.nextafter(points, direction)
    centers = np.stack(
        [
            np.nextafter(_sum_bound(edge[g], direction) / len(g), direction)
            for g in groups
        ]
    )
    return edge, centers


def _candidates(lo, hi, center_lo, center_hi):
    """A candidate's lower bound cannot exceed the smallest upper bound."""
    left = np.nextafter(lo[:, None, :] - center_hi, -np.inf)
    right = np.nextafter(hi[:, None, :] - center_lo, np.inf)
    # Distance to an interval containing zero has lower bound zero.
    near = np.maximum(0, np.maximum(left, -right))
    far = np.maximum(-left, right)
    lower = _sum_bound(np.nextafter(near * near, -np.inf).transpose(2, 0, 1), -np.inf)
    upper = _sum_bound(np.nextafter(far * far, np.inf).transpose(2, 0, 1), np.inf)
    return lower <= upper.min(axis=1, keepdims=True)


def _exact_hit(point, own, candidates, center, tie_method):
    coords = list(map(Fraction.from_float, point))

    def squared(c):
        return sum((x - m) ** 2 for x, m in zip(coords, center(c), strict=True))

    distance = squared(own)
    for rival in candidates:
        if rival == own:
            continue
        other = squared(rival)
        if other < distance or (
            other == distance and (tie_method == "strict" or rival < own)
        ):
            return False
    return True


def centroid_hits(points, encoded, tie_method):
    """Return a boolean per row. Class IDs follow sorted label order."""
    sizes = np.bincount(encoded)
    groups = np.split(np.argsort(encoded, kind="stable"), sizes.cumsum()[:-1])
    exact_centers = {}

    def center(c):
        if c not in exact_centers:
            group = points[groups[c]]
            exact_centers[c] = [
                sum(map(Fraction.from_float, col)) / len(group) for col in group.T
            ]
        return exact_centers[c]

    hits = np.empty(len(points), dtype=bool)
    # Bound the row-by-class-by-feature distance temporaries.
    row_bytes = 96 * len(groups) * points.shape[1]
    with np.errstate(under="ignore"):
        exponent = int(np.frexp(np.abs(points).max())[1])
        scaled = np.ldexp(points, -exponent)
        lo, center_lo = _bounds(scaled, groups, -np.inf)
        hi, center_hi = _bounds(scaled, groups, np.inf)
        for block in iter_row_blocks(len(points), row_bytes):
            possible = _candidates(lo[block], hi[block], center_lo, center_hi)
            own = encoded[block]
            passed = possible[np.arange(len(own)), own]
            uncertain = passed & (possible.sum(axis=1) > 1)
            for i in np.flatnonzero(uncertain):
                passed[i] = _exact_hit(
                    points[block.start + i],
                    own[i],
                    np.flatnonzero(possible[i]),
                    center,
                    tie_method,
                )
            hits[block] = passed
    return hits
