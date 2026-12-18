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


def _scaled_moments(stats):
    a, b, c = stats.sum_orig_squared, stats.sum_emb_squared, stats.sum_product
    if stats.max_orig <= 0 or stats.max_emb <= 0:
        raise ValueError(
            "Scale-normalized stress is undefined when all pairwise distances are zero"
        )
    if not all(map(math.isfinite, (a, b, c))) or min(a, b) <= 0 or c < 0:
        raise ValueError("Invalid Scale-Normalized Stress moments")
    # Convert the two norms to order-one magnitudes. Scaling by powers
    # of two preserves exact ratios such as u = 2v.
    ex = math.frexp(a)[1] // 2
    ey = math.frexp(b)[1] // 2
    aa = math.ldexp(a, -2 * ex)
    bb = math.ldexp(b, -2 * ey)
    cc = math.ldexp(c, -ex - ey)
    if not c:
        raise ValueError(
            "Scale-normalized stress requires a positive distance dot product"
        )
    if cc > math.sqrt(aa * bb) * (1 + 1e-12):
        raise ValueError("Invalid Scale-Normalized Stress dot product")
    return ex, ey, aa, bb, cc


def fit(stats, blocks):
    """Project onto the distance vector using one global fit across blocks."""
    ex, ey, a, b, c = _scaled_moments(stats)
    # Project in binary units, then divide by the input norm. This is
    # the residual of the unit input along the unit projection direction.
    weight = c / b
    residual = 0.0
    with np.errstate(under="ignore"):
        for u, v in blocks:
            if not u.size:  # A final diagonal block can contain just one row.
                continue
            delta = np.ldexp(np.asarray(u, dtype=np.float64), -ex)
            projected = np.ldexp(np.asarray(v, dtype=np.float64), -ey)
            projected *= weight
            delta -= projected
            # Sum contiguous squares pairwise. Rescue tiny nonzero errors
            # before squaring and combine block norms without squaring again.
            peak = max(abs(float(delta.min())), abs(float(delta.max())))
            if not peak:
                continue
            shift = min(0, math.frexp(peak)[1] + 450)
            if shift:
                np.ldexp(delta, -shift, out=delta)
            np.square(delta, out=delta)
            block_norm = math.ldexp(math.sqrt(float(np.sum(delta))), shift)
            residual = math.hypot(residual, block_norm)
    score = residual / math.sqrt(a)
    if not math.isfinite(score) or score > 1 + 1e-12:
        raise ValueError("Invalid Scale-Normalized Stress residual")
    return min(1.0, score)


def fitted_from_statistics(stats):
    """Use the directly evaluated residual, or moments from an older cache."""
    _, _, a, b, c = _scaled_moments(stats)
    if stats.fitted_stress is not None:
        score = stats.fitted_stress
    elif stats.scale_residual_squared is not None:
        score = math.sqrt(stats.scale_residual_squared) / math.sqrt(
            stats.sum_orig_squared
        )
    else:
        # Without the pair source, rounded moments limit accuracy near zero.
        cosine = min(1.0, c / math.sqrt(a * b))
        score = math.sqrt((1 - cosine) * (1 + cosine))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid Scale-Normalized Stress residual")
    return float(score)
