"""Pearson correlation of two global midrank vectors."""

import math

import numpy as np
from numba import config, njit

from . import pair_ranks


def block_size(count: int) -> int:
    """Bound each int64 subtotal. Zero selects arbitrary-precision products."""
    return min(65536, (2**63 - 1) // max(1, (count - 1) ** 2))


def from_products(blocks):
    """Combine blocks with Python integers, rounding only at normalization."""
    xx = yy = xy = 0
    for a, b, c in blocks:
        xx += int(a)
        yy += int(b)
        xy += int(c)
    if not xx or not yy:
        raise ValueError("Spearman correlation is undefined for constant distances")
    # Form the bounded ratio before rounding. In particular, identical
    # ranks must give exactly 1 even if xx itself is inexact in float64.
    return math.copysign(math.sqrt((xy * xy) / (xx * yy)), xy)


@njit(cache=True, nogil=True)
def _subtotal(x, y, offset):
    """Fused integer products for one overflow-bounded block of midranks."""
    xx = yy = xy = 0
    for i in range(len(x)):
        a = int(2 * x[i]) - offset
        b = int(2 * y[i]) - offset
        xx += a * a
        yy += b * b
        xy += a * b
    return xx, yy, xy


def _products(x, y):
    # Average ranks have mean (m+1)/2 even with ties. Doubling makes
    # every centered value an integer in [1-m,m-1].
    m = len(x)
    limit = block_size(m)
    if not limit:
        for u, v in zip(x, y, strict=True):
            a, b = int(2 * u) - m - 1, int(2 * v) - m - 1
            yield a * a, b * b, a * b
        return
    if not config.DISABLE_JIT and m == len(y) and m >= 524288:
        for i in range(0, m, limit):
            yield _subtotal(x[i : i + limit], y[i : i + limit], m + 1)
        return
    for i in range(0, m, limit):
        a = (2 * x[i : i + limit]).astype(np.int64) - (m + 1)
        b = (2 * y[i : i + limit]).astype(np.int64) - (m + 1)
        yield a @ a, b @ b, a @ b


def correlation(x, y):
    return from_products(_products(x, y))


@njit(cache=True, nogil=True)
def _replace_with_midranks(ordered):
    """Replace each run of equal lengths in a private vector by its rank."""
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and ordered[stop] == ordered[start]:
            stop += 1
        rank = (start + stop + 1) * 0.5
        for i in range(start, stop):
            ordered[i] = rank
        start = stop


def ordered_correlation(original_ranks, distances):
    """A common permutation of both spaces preserves all three products."""
    if config.DISABLE_JIT or len(distances) < 524288 or distances.dtype != np.float64:
        return correlation(original_ranks, pair_ranks.ranks(distances))
    aligned, ordered, _ = pair_ranks.order(distances, paired=original_ranks)
    _replace_with_midranks(ordered)
    return correlation(aligned, ordered)


def validate_distances(distances):
    if not np.isfinite(distances).all():
        raise ValueError("Spearman distances must be finite")
    if np.min(distances) == np.max(distances):
        raise ValueError("Spearman correlation is undefined for constant distances")
