"""Gap Index for measuring distortion in empty regions of 2D projections.

The algorithm and original implementation were created by Jaume Ros,
Alessio Arleo, and Fernando Paulovich:

    Measuring Distortion in the Empty Regions of Dimensionality Reduction
    Scatterplots with the Gap Index. arXiv:2607.28324 (2026).

This module is adapted from the authors' MIT-licensed implementation at
https://codeberg.org/jros/gap-index, revision
0a11e4887864fe5d41526d8487eea33685b8f0b4. See
LICENSES/gap-index-MIT.txt and THIRD_PARTY_NOTICES.md for attribution.
"""

# Copyright (c) 2026 Jaume Ros, Alessio Arleo, Fernando Paulovich
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import numpy as np
import numpy.typing as npt
from scipy.spatial import distance

from zadu.engine.workspace import gap_row_bytes, gap_workspace
from zadu.kernels.gap import integer_rows, triangulate

DistanceMetric = str | Callable[[npt.NDArray, npt.NDArray], float]
_AREA_WORK_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class GapIndexResult:
    """Detailed Gap Index result shared by scoring and regional analysis."""

    score: float
    triangles: npt.NDArray[np.integer]
    deformations: npt.NDArray[np.float64]
    original_relative_areas: npt.NDArray[np.float64]
    embedded_relative_areas: npt.NDArray[np.float64]


def _validate_inputs(
    orig: npt.NDArray, emb: npt.NDArray, metric: DistanceMetric
) -> tuple[npt.NDArray, npt.NDArray]:
    orig_array = np.asarray(orig)
    emb_array = np.asarray(emb, dtype=float)

    if orig_array.ndim != 2:
        raise ValueError(f"orig must be a 2D array, got shape {orig_array.shape}")
    if emb_array.ndim != 2 or emb_array.shape[1] != 2:
        raise ValueError(
            "Gap Index requires a 2D embedding with shape (n, 2), "
            f"got {emb_array.shape}"
        )
    if orig_array.shape[0] != emb_array.shape[0]:
        raise ValueError(
            "orig and emb must have the same number of rows "
            f"(orig={orig_array.shape[0]}, emb={emb_array.shape[0]})"
        )
    if emb_array.shape[0] < 3:
        raise ValueError("Gap Index requires at least 3 points")
    if not np.all(np.isfinite(emb_array)):
        raise ValueError("emb must contain only finite values")

    if metric == "precomputed":
        n = emb_array.shape[0]
        if orig_array.shape != (n, n):
            raise ValueError(
                "For metric='precomputed', orig must be a square (n, n) "
                f"distance matrix, got {orig_array.shape}"
            )
        orig_array = np.asarray(orig_array, dtype=float)
        if not np.all(np.isfinite(orig_array)):
            raise ValueError("The precomputed distance matrix must be finite")
        if np.any(orig_array < 0):
            raise ValueError("The precomputed distance matrix must be non-negative")
        if not np.array_equal(orig_array, orig_array.T):
            raise ValueError("The precomputed distance matrix must be symmetric")
        if np.any(np.diag(orig_array) != 0):
            raise ValueError("The precomputed distance matrix diagonal must be zero")
    elif not np.all(np.isfinite(orig_array)):
        raise ValueError("orig must contain only finite values")

    return orig_array, emb_array


def _resolve_metric(metric: DistanceMetric) -> Callable:
    if callable(metric):
        return metric
    if not isinstance(metric, str):
        raise TypeError("metric must be a scipy distance function or a metric name")

    metric_fn = getattr(distance, metric, None)
    if metric.startswith("_") or not callable(metric_fn):
        raise ValueError(
            f"Unknown scipy distance metric '{metric}'. Pass a callable distance "
            "function or use 'precomputed'."
        )
    return metric_fn


def resolve_options(n_samples, *, metric, denominator_floor):
    if n_samples < 3:
        raise ValueError("Gap Index requires at least 3 points")
    if metric != "precomputed":
        _resolve_metric(metric)
    if isinstance(denominator_floor, bool) or not isinstance(denominator_floor, Real):
        raise TypeError("denominator_floor must be a real number")
    floor = float(denominator_floor)
    if not math.isfinite(floor) or floor < 0:
        raise ValueError("denominator_floor must be finite and non-negative")
    return dict(metric=metric, denominator_floor=floor)


def _heron_squared(sides):
    """16 times area squared. Allow 32 binary64 epsilons on the longest side."""
    a, b, c = sorted(sides, reverse=True)
    if (a - b - c) * (1 << 47) > a:
        raise ValueError("Triangle edge lengths do not satisfy the triangle inequality")
    return (a + (b + c)) * max(0, c - (a - b)) * (c + (a - b)) * (a + (b - c))


def _coordinate_squared(a, b, c, cityblock):
    """Use one common integer unit so even a vanishing Gram determinant is exact."""
    u = [x - y for x, y in zip(b, a, strict=True)]
    v = [x - y for x, y in zip(c, a, strict=True)]
    if cityblock:
        return _heron_squared(
            (
                sum(map(abs, u)),
                sum(map(abs, v)),
                sum(abs(x - y) for x, y in zip(b, c, strict=True)),
            )
        )
    uu = sum(x * x for x in u)
    vv = sum(y * y for y in v)
    uv = sum(x * y for x, y in zip(u, v, strict=True))
    return uu * vv - uv * uv


def _area_block_rows(points: npt.NDArray, work_bytes: int | None = None) -> int:
    work_bytes = _AREA_WORK_BYTES if work_bytes is None else work_bytes
    return max(1, work_bytes // gap_row_bytes(points.shape[1], points.dtype.itemsize))


def _integer_area_squares(points, indices, cityblock):
    """Return exact squared areas for bounded integer coordinates, or decline."""
    if points.dtype.kind not in "iuf" or not points.size:
        return None
    d = points.shape[1]
    lo, hi = int(points.min()), int(points.max())
    limit = np.iinfo(np.int64).max
    if lo < -limit - 1 or hi > limit:
        return None
    # For integral inputs every coordinate difference is bounded by the
    # span. Bound each Gram product or all four Heron factors before casting.
    span = hi - lo
    bound = (3 * d * span) ** 4 if cityblock else (d * span**2) ** 2
    if bound > limit:
        return None
    rows = points.astype(np.int64, copy=False)
    if points.dtype.kind == "f" and not np.array_equal(points, rows):
        return None

    i, j, k = indices.T
    a = rows[i]
    u, v = rows[j] - a, rows[k] - a
    if cityblock:
        x = np.abs(u).sum(axis=1)
        y = np.abs(v).sum(axis=1)
        z = np.abs(u - v).sum(axis=1)
        # Manhattan distances satisfy the triangle inequality exactly.
        return ((x + y + z) * (y + z - x) * (x + z - y) * (x + y - z)).tolist()
    uu = np.einsum("ij,ij->i", u, u)
    vv = np.einsum("ij,ij->i", v, v)
    uv = np.einsum("ij,ij->i", u, v)
    return (uu * vv - uv * uv).tolist()


def _split_coordinates(points):
    """Split each coordinate into three signed chunks in a shared binary unit."""
    if points.dtype.kind != "f" or points.dtype.itemsize > 8 or not points.size:
        return None
    x = points.astype(np.float64, copy=False)
    # x = m * 2**(e-53). The lowest bit of m determines the exact
    # denominator, including for subnormals. Match integer_rows' unit
    # so alignment and integer square roots stay independent of block size.
    frac, e = np.frexp(x)
    m = (frac * (1 << 53)).astype(np.int64)
    low_exp = np.frexp(m & -m)[1]
    shift = int(np.max(54 - e - low_exp, where=m != 0, initial=0))
    # Choose the smallest width with |scaled| < 2**(3*width - 1).
    # The largest coefficient of a squared length
    # sums three products per dimension, each at most base**2 in magnitude.
    bits = int(e.max(where=m != 0, initial=-1074)) + shift
    width = max(1, (bits + 3) // 3)
    if 3 * points.shape[1] * (1 << (2 * width)) >= 1 << 63:
        return None

    # Every subtraction removes the nearest multiple of a power of two.
    # These residuals are exact and each digit has magnitude <= base/2.
    base = float(1 << width)
    scaled = np.ldexp(x, shift)
    high = np.rint(scaled / base**2)
    rest = scaled - high * base**2
    middle = np.rint(rest / base)
    low = rest - middle * base
    return (
        tuple(part.astype(np.int64) for part in (high, middle, low)),
        1 << shift,
        width,
    )


def _split_area_squares(points, indices, cityblock):
    """Batch exact side lengths or their squares for binary floating inputs."""
    split = _split_coordinates(points)
    if split is None:
        return None
    digits, scale, width = split
    i, j, k = indices.T
    left = np.concatenate((i, i, j))
    right = np.concatenate((j, k, k))
    a, b, c = (part[left] - part[right] for part in digits)

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    n = len(indices)
    if cityblock:
        sign = np.where(points[left] < points[right], -1, 1)
        parts = (dot(sign, digit).tolist() for digit in (a, b, c))
        lengths = [
            (x << (2 * width)) + (y << width) + z
            for x, y, z in zip(*parts, strict=True)
        ]
        sides = zip(lengths[:n], lengths[n : 2 * n], lengths[2 * n :], strict=True)
        return [_heron_squared(row) for row in sides], scale

    # Expand the square of a*B**2 + b*B + c with B = 2**width.
    coefficients = (
        dot(a, a),
        2 * dot(a, b),
        dot(b, b) + 2 * dot(a, c),
        2 * dot(b, c),
        dot(c, c),
    )
    squares = [
        (p << (4 * width)) + (q << (3 * width)) + (r << (2 * width)) + (s << width) + t
        for p, q, r, s, t in zip(*(v.tolist() for v in coefficients), strict=True)
    ]
    edges = zip(squares[:n], squares[n : 2 * n], squares[2 * n :], strict=True)
    # Recover the exact Gram product from squared edge lengths.
    return [u * v - ((u + v - w) // 2) ** 2 for u, v, w in edges], scale


def _area_block(points, block, metric):
    if metric in ("euclidean", "cityblock"):
        ids, inverse = np.unique(block, return_inverse=True)
        indices = inverse.reshape(-1, 3)
        coords = points[ids]
        city = metric == "cityblock"
        squares = _integer_area_squares(coords, indices, city)
        if squares is not None:
            return squares, 1
        if len(indices) >= 32:
            split = _split_area_squares(coords, indices, city)
            if split is not None:
                return split
        rows, scale = integer_rows(coords.tolist())
        return [
            _coordinate_squared(rows[i], rows[j], rows[k], city)
            for i, j, k in indices.tolist()
        ], scale
    if metric == "precomputed":
        i, j, k = block.T
        sides = np.column_stack((points[i, j], points[i, k], points[j, k]))
    else:
        fn = _resolve_metric(metric)
        sides = np.asarray(
            [
                (
                    fn(points[i], points[j]),
                    fn(points[i], points[k]),
                    fn(points[j], points[k]),
                )
                for i, j, k in block
            ],
            dtype=float,
        )
    if (
        sides.shape != (len(block), 3)
        or not np.isfinite(sides).all()
        or np.any(sides < 0)
    ):
        raise ValueError(
            "Triangle edge lengths must be finite and non-negative scalars"
        )
    rows, scale = integer_rows(sides.tolist())
    return [_heron_squared(row) for row in rows], scale


def _area_squares(points, triangles, metric, work_bytes=None):
    """Keep the per-block integer unit with each squared area."""
    if metric == "precomputed":
        budget = _AREA_WORK_BYTES if work_bytes is None else work_bytes
        size = max(1, budget // gap_row_bytes(2))
    else:
        size = _area_block_rows(points, work_bytes)
    areas = []
    for start in range(0, len(triangles), size):
        squares, scale = _area_block(points, triangles[start : start + size], metric)
        areas.extend((a, scale) for a in squares)
    return areas


def _compute_areas(points, triangles, metric, work_bytes=None):
    """Normalize before converting to float so extreme coordinate scales cancel."""
    return _area_shares(_area_squares(points, triangles, metric, work_bytes))


def _area_shares(areas):
    # Align squared areas before taking roots so changing the block size
    # cannot change rounding. The metric-specific area factor cancels.
    unit = max(d for _, d in areas)
    aligned = [math.isqrt((a << 128) * (unit // d) ** 4) for a, d in areas]
    total = sum(aligned)
    if total == 0:
        raise ValueError("Gap Index is undefined when all triangle areas are zero")
    return np.array([a / total for a in aligned])


def compute(
    orig: npt.NDArray,
    emb: npt.NDArray,
    metric: DistanceMetric = "euclidean",
    *,
    denominator_floor: float = 0.0,
    working_memory_bytes: int | None = None,
) -> GapIndexResult:
    """Compute the Gap Index score and per-triangle regional distortions.

    ``metric`` may be a scipy distance function, the name of one, or
    ``"precomputed"`` when ``orig`` is an ``(n, n)`` distance matrix.
    The embedding is always measured with Euclidean distance, matching the
    original formulation. Set denominator_floor=1e-6 for the earlier
    deformation denominator. The weights always use the larger area share.
    """

    orig_array, emb_array = _validate_inputs(orig, emb, metric)

    floor = resolve_options(
        len(orig_array), metric=metric, denominator_floor=denominator_floor
    )["denominator_floor"]
    workspace = gap_workspace(
        len(orig_array),
        orig_array.shape[1],
        emb_array.shape[1],
        max(orig_array.dtype.itemsize, emb_array.dtype.itemsize),
        precomputed=metric == "precomputed",
    )
    work_bytes = workspace.block_bytes(working_memory_bytes)
    triangles, embedded_areas = triangulate(emb_array)
    original_areas = _compute_areas(orig_array, triangles, metric, work_bytes)
    score, deformations = _score(original_areas, embedded_areas, floor)
    return GapIndexResult(
        score=score,
        triangles=triangles,
        deformations=np.clip(deformations, -1.0, 1.0),
        original_relative_areas=original_areas,
        embedded_relative_areas=embedded_areas,
    )


def _score(original_areas, embedded_areas, floor):
    max_areas = np.maximum(original_areas, embedded_areas)
    denominator = np.maximum(max_areas, floor)
    deformations = np.divide(
        embedded_areas - original_areas,
        denominator,
        out=np.zeros_like(max_areas),
        where=denominator > 0,
    )
    score = float(np.sum(np.abs(deformations) * max_areas) / np.sum(max_areas))

    return float(np.clip(score, 0.0, 1.0)), deformations


def gap_index(
    orig: npt.NDArray,
    emb: npt.NDArray,
    metric: DistanceMetric = "euclidean",
    *,
    denominator_floor: float = 0.0,
    working_memory_bytes: int | None = None,
) -> float:
    """Return the scalar Gap Index using the original API naming."""

    return compute(
        orig,
        emb,
        metric=metric,
        denominator_floor=denominator_floor,
        working_memory_bytes=working_memory_bytes,
    ).score


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    metric: DistanceMetric = "euclidean",
    *,
    denominator_floor: float = 0.0,
    working_memory_bytes: int | None = None,
) -> dict[str, float]:
    """Return the Gap Index through ZADU's standard measure contract."""

    return {
        "gap_index": gap_index(
            orig,
            emb,
            metric=metric,
            denominator_floor=denominator_floor,
            working_memory_bytes=working_memory_bytes,
        )
    }
