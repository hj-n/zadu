"""Binary units for the normalized Stress numerator and denominator."""

import math

import numpy as np


def point_exponent(points):
    """Choose one distance unit per space before squaring coordinates."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    varying = hi != lo
    if not varying.any():
        return 0
    peak = max(abs(float(lo[varying].min())), abs(float(hi[varying].max())))
    e = math.frexp(peak)[1]
    return e if abs(e) > 400 else 0


def scale_points(points, exponent):
    if not exponent:
        return points
    # A huge constant feature has no effect on a distance and could
    # overflow when magnifying the other features.
    data = np.asarray(points, dtype=np.float64)
    with np.errstate(under="ignore"):
        return np.ldexp(
            data,
            -exponent,
            where=data.max(axis=0) != data.min(axis=0),
            out=np.zeros_like(data),
        )


def difference(u, v, exponents):
    """Subtract lengths in common units, returning the residual and its unit."""
    dx, dy = exponents
    if dx == dy:
        return u - v, dx
    if not v.any():
        return u, dx
    if not u.any():
        return -v, dy
    e = max(dx, dy)
    with np.errstate(under="ignore"):
        if dx < dy:
            delta = np.ldexp(u, dx - e)
            delta -= v
        else:
            delta = np.ldexp(v, dy - e)
            np.subtract(u, delta, out=delta)
    return delta, e


def repair_short_lengths(distances, left, right=None):
    """Revisit only pairs at risk of losing a short length when squaring.

    A single power-of-two scale can still leave subnormal squares in
    data with a wide range of lengths. The input is a fresh distance
    block, either condensed or rectangular.
    """
    if not distances.size or distances.min() >= 2.0**-500:
        return distances

    def tiny(points):
        return np.any((points != 0) & (np.abs(points) < 2.0**-445))

    if not tiny(left) and (right is None or not tiny(right)):
        return distances
    offset = 0
    for i, x in enumerate(left):
        if right is None:
            rows = left[i + 1 :]
            row = distances[offset : offset + len(rows)]
            offset += len(rows)
        else:
            rows, row = right, distances[i]
        for j in np.flatnonzero(row < 2.0**-500):
            row[j] = math.dist(x, rows[j])
    return distances
