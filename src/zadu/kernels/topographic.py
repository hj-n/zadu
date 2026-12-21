"""Signed averages of Topographic Product prefixes (Bauer & Pawelzik, 1992)."""

import math

import numpy as np
from numba import njit
from scipy.spatial.distance import cdist

from . import ranking


def _coincident(space):
    raise ValueError(
        f"Topographic Product is undefined for zero-distance {space}-space "
        "neighbors (coincident points)"
    )


def _logs(lengths, space):
    if not np.isfinite(lengths).all() or np.any(lengths < 0):
        raise ValueError("Topographic Product requires finite non-negative distances")
    if np.any(lengths == 0):
        _coincident(space)
    return np.log(lengths, out=lengths)


def _exact_differences(points, a, b, start, space):
    # The integer keys share a binary denominator. Subtract the exponents
    # before converting to float so a large common scale cancels exactly.
    def parts(i, j):
        square = ranking._exact_squared(points, i, int(j))
        if not square:
            _coincident(space)
        power = square.bit_length() - 1
        return power, math.log(square / (1 << power))

    result = np.empty(a.shape, dtype=np.float64)
    for row in range(len(a)):
        for rank in range(a.shape[1]):
            ea, la = parts(start + row, a[row, rank])
            eb, lb = parts(start + row, b[row, rank])
            result[row, rank] = 0.5 * ((eb - ea) * math.log(2) + (lb - la))
    return result


def uses_distance_tile(points, k):
    """The wide Euclidean path reads rows in place and stores only distances."""
    return (
        2 * k >= len(points)
        and points.dtype == np.float64
        and points.flags.c_contiguous
    )


def _differences(points, space, matrix, geodesic, k):
    """Return a block evaluator for log d(i,b) - log d(i,a)."""
    if matrix is not None:
        if np.count_nonzero(matrix) != len(points) * (len(points) - 1):
            _coincident(space)

        def from_matrix(a, b, start):
            rows = np.arange(start, start + len(a))[:, None]
            return _logs(matrix[rows, b], space) - _logs(matrix[rows, a], space)

        return from_matrix

    if geodesic is not None:
        # acos(sin(phi)**2 + cos(phi)**2) may round above zero even
        # at identical coordinates. Only longitude and latitude matter.
        if len(np.unique(points[:, :2], axis=0)) < len(points):
            _coincident(space)

        def distance(ids, start):
            return _logs(
                geodesic(points, ids, start, start + len(ids), geodesic=True), space
            )

    elif ranking._guard(points) is None:
        return lambda a, b, start: _exact_differences(points, a, b, start, space)
    elif uses_distance_tile(points, k):

        def wide_prefix(a, b, start):
            # For wide prefixes one bounded tile costs less than two
            # gathers. Only the selected entries participate in the score.
            tile = cdist(points[start : start + len(a)], points, "sqeuclidean")
            rows = np.arange(len(a))[:, None]
            return 0.5 * (_logs(tile[rows, b], space) - _logs(tile[rows, a], space))

        return wide_prefix
    else:

        def distance(ids, start):
            selected = np.asarray(points[ids], dtype=np.float64)
            centers = np.asarray(points[start : start + len(ids)], dtype=np.float64)
            selected -= centers[:, None, :]
            squares = np.einsum("ijk,ijk->ij", selected, selected)
            return 0.5 * _logs(squares, space)

    return lambda a, b, start: distance(b, start) - distance(a, start)


@njit
def _accumulate(delta, totals, errors):
    """Neumaier sums across anchors, independent of the block boundaries."""
    for row in range(delta.shape[0]):
        for r in range(delta.shape[1]):
            value, total = delta[row, r], totals[r]
            updated = total + value
            if abs(total) >= abs(value):
                errors[r] += (total - updated) + value
            else:
                errors[r] += (value - updated) + total
            totals[r] = updated


def scores(
    orig, emb, orig_ids, emb_ids, block_rows, *, matrices=(None, None), geodesic=None
):
    """Compute every cutoff in a single traversal of the ordered neighbors."""
    k = orig_ids.shape[1]
    x = _differences(orig, "original", matrices[0], geodesic, k)
    y = _differences(emb, "embedded", matrices[1], None, k)
    return prefix_scores(orig_ids, emb_ids, block_rows, x, y)


def prefix_scores(orig_ids, emb_ids, block_rows, x, y):
    """Reduce log differences, including those from cached training distances."""
    n, k = orig_ids.shape
    lengths = np.arange(1, k + 1, dtype=np.float64)
    totals, errors = np.zeros(k), np.zeros(k)
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        a, b = orig_ids[start:stop], emb_ids[start:stop]
        delta = x(a, b, start) + y(a, b, start)
        _accumulate(delta, totals, errors)

    # The rank sum and the anchor sum commute. Each prefix of width t
    # contributes its cumulative log product divided by 2t.
    prefixes = np.cumsum(totals + errors)
    if k == n - 1:
        # Both full lists contain all other IDs. This prefix contributes
        # zero but still counts in the average.
        prefixes[-1] = 0
    prefixes /= 2 * lengths
    return np.cumsum(prefixes) / (n * lengths)
