"""Empirical distance-to-measure profiles and scale-safe density comparisons."""

from fractions import Fraction
from math import fsum

import numpy as np
from scipy.spatial.distance import cdist

from zadu.engine.resources import ChazalProfile
from zadu.kernels import ranking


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


def _fill_profiles(rows, cuts, values, start):
    """Put precisely the required distances in the original summation order."""
    width = max(k + int(part > 0) for k, part, _ in cuts.values())
    if width * 2 < rows.shape[1]:
        rows.partition(width - 1, axis=1)
        rows[:, :width].sort(axis=1)
    else:
        rows.sort(axis=1)
    for mass, cut in cuts.items():
        values[mass][start : start + len(rows)] = _rms(rows, *cut)


def _packed_panels(pairs, n, width):
    """Copy the strict upper triangle in pdist order. Never write to the cache."""
    offset = 0
    for start in range(0, n, width):
        panel = np.empty((min(width, n - start), n - start))
        for j, row in enumerate(panel):
            row[:j] = panel[:j, j]
            row[j] = 0.0
            end = offset + len(row) - j - 1
            row[j + 1 :] = pairs[offset:end]
            offset = end
        yield start, panel


def grid_distances(points, width, *, triangular):
    for start, panel in ranking.grid_squared_tiles(
        points, width, triangular=triangular
    ):
        np.sqrt(panel, out=panel)
        yield start, panel
        del panel


def triangular_profiles(
    points, sigmas, masses, working_bytes, distance=cdist, *, condensed_pairs=None
):
    """Share symmetric Euclidean tiles if the temporary memory plan allows.

    Each panel covers a row block and the columns from its start onward.
    Diagonal tiles are square. At most (n*n + n*width)/2 doubles are
    retained. Reserve two dense blocks and extra space for row reductions.
    """
    from zadu.measures.utils.pairwise_dist import gaussian_kernel

    n = len(points)
    width = min(128, n // 8, (working_bytes - 4 * n * n) // (24 * n))
    if width < 32:
        return None
    scaled, exponent, kernel = euclidean(points, distance)
    if kernel is not distance:
        return None
    workspace = 4 * n * n + 24 * n * width
    if condensed_pairs is not None and not exponent:
        method = "condensed_pairs"
        tiles = _packed_panels(condensed_pairs, n, width)
    elif workspace + 8 * n <= working_bytes and ranking.can_use_grid_tiles(scaled):
        method = "integer_grid"
        workspace += 8 * n  # one squared norm per point
        tiles = grid_distances(scaled, width, triangular=True)
    else:
        method = "cdist"
        tiles = (
            (i, kernel(scaled[i : i + width], scaled[i:])) for i in range(0, n, width)
        )
    panels = []
    diameter = 0.0
    for start, panel in tiles:
        peak = float(panel.max())
        if not np.isfinite(peak):
            raise ValueError("Profiles require finite distances")
        diameter = max(diameter, peak)
        panels.append((start, panel))
    if diameter <= 0:
        raise ValueError("Profiles require a positive diameter")

    densities = {s: np.empty(n) for s in sigmas}
    cuts = {m: _cut(n, m) for m in masses}
    values = {m: np.empty(n) for m in masses}
    single = len(sigmas) == 1 and not masses
    if single:
        for _, panel in panels:
            panel /= diameter
            gaussian_kernel(panel, sigmas[0], panel)

    for start, panel in panels:
        stop = start + len(panel)
        rows = np.empty((stop - start, n))
        # Restore column order before summation. Separate sums for two
        # triangular halves would alter the rounding of the reduction.
        for left, other in panels:
            if left == start:
                break
            rows[:, left : left + len(other)] = other[:, start - left : stop - left].T
        rows[:, start:] = panel
        if single:
            densities[sigmas[0]][start:stop] = rows.sum(axis=1)
        elif sigmas:
            work = np.empty_like(rows)
            for sigma in sigmas:
                np.divide(rows, diameter, out=work)
                gaussian_kernel(work, sigma, work)
                densities[sigma][start:stop] = work.sum(axis=1)
            del work
        if cuts:
            _fill_profiles(rows, cuts, values, start)
        del rows

    for d in densities.values():
        d /= d.sum()
    profiles = {m: ChazalProfile(v, diameter, exponent, m) for m, v in values.items()}
    details = dict(
        algorithm="triangular_profiles",
        source="condensed_pairs" if method == "condensed_pairs" else "points",
        distance_method=method,
        block_rows=width,
        block_count=len(panels),
        distance_passes=int(method != "condensed_pairs"),
        distance_cells=(
            0 if method == "condensed_pairs" else sum(a.size for _, a in panels)
        ),
        maximum_distance=diameter,
        distance_exponent=exponent,
        working_bytes=workspace,
        fused_sigmas=list(sigmas),
        fused_masses=list(masses),
    )
    return densities, profiles, details


def profiles(
    points, masses, *, matrix=None, geodesic_block=None, working_bytes=32 << 20
):
    """Order the required prefix of each distance row once for all masses."""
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
        peak = float(rows.max())
        if not np.isfinite(peak) or rows.min() < 0:
            raise ValueError("Chazal DTM needs finite non-negative distances")
        diameter = max(diameter, peak)
        _fill_profiles(rows, cuts, values, start)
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
                packed = triangular_profiles(points, (sigma,), (), 64 << 20)
                if packed is not None:
                    return packed[0][sigma]
                scaled, _, distance = euclidean(points)
                matrix = distance(scaled, scaled)
            return distance_matrix_to_density(matrix, sigma)

        matrices = distance_pair(distance_matrices, n)
        densities = tuple(
            build(p, m) for p, m in zip((orig, emb), matrices, strict=True)
        )
    return tuple(validate_density(v, n) for v in pair(densities, "densities"))
