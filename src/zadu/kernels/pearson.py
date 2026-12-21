"""Numerical safeguards for the Pearson correlation of pair lengths."""

from dataclasses import replace
from decimal import Decimal, localcontext
from itertools import combinations

import numpy as np


def scaled_points(points):
    """Use only for Euclidean resources consumed exclusively by correlations."""
    maximum = max(abs(float(points.min())), abs(float(points.max())))
    exponent = int(np.frexp(maximum)[1])
    if -400 <= exponent <= 400:
        return points
    with np.errstate(under="ignore"):
        return np.ldexp(np.asarray(points, dtype=np.float64), -exponent)


def _shifted_lengths(points, matrix, geodesic_block=None, *, unit=None):
    """Stream differences from the first length, preserving sub-ulp gaps."""
    if geodesic_block is not None:
        first = None
        for i in range(len(points) - 1):
            row = geodesic_block(points[i : i + 1], points[i + 1 :])[0]
            for distance in row:
                length = Decimal.from_float(float(distance))
                if first is None:
                    first = length
                yield length - first
        return
    if matrix is not None:
        first = Decimal.from_float(float(matrix[0, 1]))
        for i, j in combinations(range(len(points)), 2):
            yield Decimal.from_float(float(matrix[i, j])) - first
        return

    # A common binary denominator gives exact integer squared distances.
    # It cancels from the correlation, independently in each space.
    rows = points.tolist()
    denominator = max(v.as_integer_ratio()[1] for row in rows for v in row)
    data = [
        [a * (denominator // b) for a, b in (v.as_integer_ratio() for v in row)]
        for row in rows
    ]
    # The differentiable path needs the shifts in the same units as its
    # live distance vector. Evaluation can omit this common factor.
    divisor = None if unit is None else Decimal(denominator) * Decimal(unit)
    base = None
    for x, y in combinations(data, 2):
        square = sum((a - b) ** 2 for a, b in zip(x, y, strict=True))
        if base is None:
            base = square
            root = Decimal(base).sqrt()
        # Subtract exact squares first. Rounding two square roots separately
        # can make distinct distances indistinguishable at any fixed precision.
        shift = (
            Decimal(0)
            if square == base
            else Decimal(square - base) / (Decimal(square).sqrt() + root)
        )
        yield shift if divisor is None else shift / divisor


def refine(statistics, orig, emb, matrices=(None, None), *, geodesic_block=None):
    """Revisit ill-conditioned lengths without storing a second pair table."""
    s = statistics
    if (
        s.max_orig - s.min_orig > 1e-3 * s.max_orig
        and s.max_emb - s.min_emb > 1e-3 * s.max_emb
    ):
        return s
    if s.max_orig == 0 and (matrices[0] is not None or not np.any(orig != orig[0])):
        return s
    if s.max_emb == 0 and (matrices[1] is not None or not np.any(emb != emb[0])):
        return s
    with localcontext() as ctx:
        ctx.prec = 64
        sx = sy = xx = yy = xy = Decimal(0)
        left = _shifted_lengths(orig, matrices[0], geodesic_block)
        right = _shifted_lengths(emb, matrices[1])
        for x, y in zip(left, right, strict=True):
            sx += x
            sy += y
            xx += x * x
            yy += y * y
            xy += x * y
        vx = xx - sx * sx / s.count
        vy = yy - sy * sy / s.count
        if vx <= 0 or vy <= 0:
            raise ValueError("Pearson correlation is undefined for constant distances")
        value = (xy - sx * sy / s.count) / (vx * vy).sqrt()
    return replace(s, refined_pearson=float(value))
