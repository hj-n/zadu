"""Binary class scores for Label T&C (Jeon et al., TVCG 2024)."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

from zadu.kernels.dsc import centroid_hits


def pair_dsc(points, membership, tie_method, dsc_scale):
    """Keep the success fraction exact through the two directional sums."""
    hits = int(centroid_hits(points, membership, tie_method).sum())
    return dsc_score(hits, len(points), dsc_scale)


def dsc_score(hits, size, dsc_scale):
    accuracy = Fraction(int(hits), size)
    # Jeon et al. research code, hj-n/ltnc a886f50, src/ltnc/cvm.py.
    return 2 * accuracy - 1 if dsc_scale == "author" else accuracy


def _exact_ratio(points, split):
    """Resolve near-constant radii and cancellation using integer coordinates.

    Scale all binary coordinates to a common denominator. For z_i = n*x_i
    minus the sum of all x, the variance numerator of the squared radii is
    n*sum(||z_i||^4) - sum(||z_i||^2)^2. The common scale cancels from r.
    """
    n = len(points)
    ratios = [[v.as_integer_ratio() for v in row] for row in points]
    den = max(d for row in ratios for _, d in row)
    rows = [[a * (den // b) for a, b in row] for row in ratios]
    totals = list(map(sum, zip(*rows, strict=True)))
    radii = [
        sum((n * v - s) ** 2 for v, s in zip(row, totals, strict=True)) for row in rows
    ]
    variance = n * sum(t * t for t in radii) - sum(radii) ** 2
    if not variance:
        raise ValueError("zero standard deviation of squared radii")
    sums = map(sum, zip(*rows[:split], strict=True))
    between = sum((n * v - split * s) ** 2 for v, s in zip(sums, totals, strict=True))
    with localcontext() as ctx:
        ctx.prec = 50
        return float(
            Decimal(n * between) / (split * (n - split) * Decimal(variance).sqrt())
        )


def _ratio(points, split):
    """Compute B/(n*sigma) with a shared translation and scale."""
    n = len(points)
    with np.errstate(over="ignore", under="ignore"):
        shifted = points - points[0]
        scale = np.abs(shifted).max()
        if scale == 0:
            raise ValueError("zero standard deviation of squared radii")
        if not np.isfinite(scale):
            return _exact_ratio(points, split)
        shifted /= scale
        centered = shifted - shifted.mean(axis=0)
        radii = np.sum(centered * centered, axis=1)
        sigma = float(np.std(radii))
        gap = shifted[:split].mean(axis=0) - shifted[split:].mean(axis=0)
        # Recompute small spreads and nearly coincident class means. These
        # thresholds only select arithmetic, they never define equality.
        if sigma <= 0.01 * radii.max() or np.abs(gap).max() <= 1e-8:
            return _exact_ratio(points, split)
        between = (split * (n - split) / n) * float(np.sum(gap * gap))
        return between / (n * sigma)


def ch_a(points, split):
    """Binary CH-A, Jeon et al. (TPAMI 2025), equations (8)-(13).

    Rows before split form the first class. For two classes the coefficient
    from hj-n/clm 927927f is halved for (8), then halved again when writing
    the logistic with the deterministic 1/2 baseline as tanh.
    """
    ratio = _ratio(points, split)
    if ratio == 0:
        return 0.0
    log_argument = math.log(4.432010535838295 / 4) + math.log(ratio) + ratio
    # tanh(20) rounds to 1 in binary64, even if exp(log_argument) overflows.
    if log_argument >= math.log(20):
        return 1.0
    return math.tanh(math.exp(log_argument))
