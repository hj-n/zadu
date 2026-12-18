"""Empirical distance-to-measure profiles and scale-safe density comparisons."""

from fractions import Fraction
from math import fsum

import numpy as np
from scipy.spatial.distance import cdist

from zadu.engine.resources import ChazalProfile


def _hypot_block(left, right):
    """Preserve tiny separations alongside large values without squaring."""
    block = np.zeros((len(left), len(right)))
    for x, y in zip(left.T, right.T, strict=True):
        np.hypot(block, x[:, None] - y[None, :], out=block)
    return block


def euclidean(points, distance=cdist):
    """Choose one power-of-two scale per space and a safe distance kernel."""
    points = np.asarray(points, dtype=np.float64)
    maximum = max(abs(float(points.min())), abs(float(points.max())))
    exponent = int(np.frexp(maximum)[1])
    shift = 0 if -400 <= exponent <= 400 else exponent
    # A nonzero difference may be 52 bits smaller than its operands.
    # If scaling by the maximum would erase short rays, use hypot and
    # shift only as far as necessary to avoid overflow in the norm.
    smallest = np.min(np.abs(points), where=points != 0, initial=np.inf)
    if np.isfinite(smallest) and int(np.frexp(smallest)[1]) - shift < -440:
        distance = _hypot_block
        if shift > 0:
            shift = max(
                0, exponent + 1 + int(np.ceil(np.log2(points.shape[1]) / 2)) - 1023
            )
    if shift:
        with np.errstate(under="ignore"):
            points = np.ldexp(points, -shift)
    return points, shift, distance


def validate_distances(matrix, n, *, allow_zero=False):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (n, n):
        raise ValueError(f"distance_matrix must have shape ({n}, {n})")
    if not np.isfinite(matrix).all() or matrix.min() < 0:
        raise ValueError("distance_matrix must contain finite non-negative distances")
    if np.any(matrix.diagonal()) or not np.array_equal(matrix, matrix.T):
        raise ValueError("distance_matrix must be symmetric with zero diagonal")
    if not allow_zero and not matrix.max():
        raise ValueError("distance_matrix must have positive diameter")
    return matrix


def validate_density(values, n):
    p = np.asarray(values, dtype=np.float64)
    if p.shape != (n,) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError(f"density must be a positive finite vector of length {n}")
    if np.any(p > 1) or abs(fsum(p) - 1) > 1e-12:
        raise ValueError("density must sum to one within 1e-12")
    return p


def _cut(n, mass):
    # Decimal intent matters at integer cutoffs, e.g. 100 * 0.07.
    t = n * Fraction(str(mass))
    k = int(t)
    return k, float(t - k), float(t)


def _rms(rows, k, part, total):
    """Integrate the final atom fractionally, including all zero distances."""
    end = k + int(part > 0)
    scale = rows[:, end - 1]
    values = rows[:, :end] / np.where(scale == 0, 1.0, scale)[:, None]
    np.square(values, out=values)
    if part:
        values[:, k] *= part
    return scale * np.sqrt(values.sum(axis=1) / total)


def profiles(
    points, masses, *, matrix=None, geodesic_block=None, working_bytes=32 << 20
):
    """Sort each distance row once for all requested masses."""
    n = len(points)
    block_rows = min(n, working_bytes // (16 * n))
    if not block_rows:
        raise MemoryError("Chazal DTM requires at least one distance row")
    exponent = 0
    if matrix is None and geodesic_block is None:
        points, exponent, distance = euclidean(points)
    cuts = {m: _cut(n, m) for m in masses}
    values = {m: np.empty(n) for m in cuts}
    diameter = 0.0
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        if matrix is not None:
            rows = np.array(matrix[start:stop], dtype=np.float64, copy=True)
        elif geodesic_block is not None:
            rows = geodesic_block(points[start:stop], points)
            np.fill_diagonal(rows[:, start:], 0)
        else:
            rows = distance(points[start:stop], points)
        rows.sort(axis=1)
        peak = float(rows[:, -1].max())
        if not np.isfinite(peak) or rows[:, 0].min() < 0:
            raise ValueError("Chazal DTM needs finite non-negative distances")
        diameter = max(diameter, peak)
        for mass, cut in cuts.items():
            values[mass][start:stop] = _rms(rows, *cut)
        del rows
    if diameter <= 0:
        raise ValueError("Chazal DTM requires a positive diameter")
    return {m: ChazalProfile(v, diameter, exponent, m) for m, v in values.items()}


def compare(a, b):
    return float(np.mean(np.abs(a.normalized() - b.normalized())))


def density_l1(p, q):
    return float(np.abs(p - q).sum())


def pair(values, name):
    if (
        not isinstance(values, (list, tuple, np.ndarray))
        or (isinstance(values, np.ndarray) and values.ndim == 0)
        or len(values) != 2
    ):
        raise ValueError(f"{name} must contain original and embedded values")
    return values


def distance_pair(distance_matrices, n):
    matrices = (None, None)
    if distance_matrices is not None:
        matrices = tuple(
            validate_distances(a, n)
            for a in pair(distance_matrices, "distance_matrices")
        )
    return matrices


def density_pair(orig, emb, sigma, distance_matrices, densities):
    """Use the same Gaussian rows and cache contract for DTM and KL."""
    from zadu.measures.utils.pairwise_dist import distance_matrix_to_density

    n = len(orig)
    if distance_matrices is not None and densities is not None:
        raise ValueError("Supply only one pair of density or distance caches")
    if densities is None:

        def build(points, matrix):
            if matrix is None:
                scaled, _, distance = euclidean(points)
                matrix = distance(scaled, scaled)
            return distance_matrix_to_density(matrix, sigma)

        matrices = distance_pair(distance_matrices, n)
        densities = tuple(
            build(p, m) for p, m in zip((orig, emb), matrices, strict=True)
        )
    return tuple(validate_density(v, n) for v in pair(densities, "densities"))
