"""Euclidean order of the stored coordinates, with exact comparison on overlap.

The fast path only handles coordinates exactly representable in binary64, with
nonzero magnitudes in [2**-450, 2**450]. Thus even the smallest nonzero
difference is at least 2**-503 and its square is normal. Subtraction, square
and sequential nonnegative addition give relative error bounded by gamma(d+2)
(the subtraction error occurs twice). For d <= 2**30, multiplying the smaller
computed value by 1 + 8*(d+2)*eps covers the ratio (1+gamma)/(1-gamma)
including rounding of the test. Overlap triggers an integer comparison, never
a decision that the distances are equal. No square root or BLAS dot product
participates in this test.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from zadu.engine.resources import compact_index_dtype

# Budget for the distance tile and scratch, plus sorting and scanning one row.
RANK_CELL_BYTES = 64
DEFAULT_WORK_BYTES = 64 * 1024**2
# Counting against a few thresholds beats sorting long rows. Bound both
# k and any boundary tie expansion to avoid quadratic work per row.
MAX_SELECTED = 24


@dataclass
class RankStats:
    integer_grid: bool = False
    dyadic_cache: bool = False
    histogram_rows: int = 0
    selected_rows: int = 0
    fallback_rows: int = 0
    refined_rows: int = 0
    refined_candidates: int = 0
    boundary_tie_rows: int = 0


@dataclass
class RankRow:
    """IDs in index order, with equality flags between consecutive distances."""

    indices: np.ndarray
    tied: np.ndarray

    def inverse(self, n: int) -> np.ndarray:
        if len(self.indices) != n - 1:
            raise ValueError("Inverse ranks require the full row")
        ranks = np.zeros(n, dtype=compact_index_dtype(n))
        ranks[self.indices] = np.arange(1, n, dtype=ranks.dtype)
        return ranks

    def intervals(self) -> tuple[np.ndarray, np.ndarray]:
        """Inclusive 1-based rank intervals, aligned to indices (including boundary ties)."""
        gaps = np.flatnonzero(~self.tied)
        edges = np.empty(len(gaps) + 2, dtype=np.int64)
        edges[0], edges[-1] = 0, len(self.indices)
        edges[1:-1] = gaps + 1
        sizes = np.diff(edges)
        return np.repeat(edges[:-1] + 1, sizes), np.repeat(edges[1:], sizes)


def _guard(points: np.ndarray) -> float | None:
    if points.dtype.kind not in "biuf":
        raise TypeError("Euclidean ranking requires real numeric coordinates")
    d = points.shape[1]
    if points.dtype.itemsize > 8 or d > 2**30:
        return None
    if points.dtype.kind in "biu":
        limit = max(abs(int(points.min())), abs(int(points.max())))
        if limit > 2**53:
            return None
        if 4 * d * limit**2 <= 2**53:
            return 1.0
    else:
        integral = True
        limit = 0.0
        for column in points.T:
            magnitude = np.abs(column.astype(np.float64, copy=False))
            limit = max(limit, float(magnitude.max()))
            if limit > 2.0**450 or np.any((magnitude != 0) & (magnitude < 2.0**-450)):
                return None
            if integral and np.any(magnitude != np.floor(magnitude)):
                integral = False
        if integral and 4 * d * limit**2 <= 2**53:
            return 1.0
    return float(1 + 8 * (d + 2) * np.finfo(np.float64).eps)


def squared_block(points: np.ndarray, start: int, stop: int) -> np.ndarray:
    """No n*n*d temporary. Each binary64 operation rounds before the next."""
    sums = np.zeros((stop - start, len(points)), dtype=np.float64)
    tmp = np.empty_like(sums)
    for col in points.T:
        np.subtract(col[start:stop, None], col[None, :], out=tmp, dtype=np.float64)
        np.square(tmp, out=tmp)
        np.add(sums, tmp, out=sums)
    return sums


def _exact_squared(points: np.ndarray, i: int, j: int) -> int:
    """All keys within an array use the same binary denominator."""
    if points.dtype.kind in "biu":
        return sum(
            (int(x) - int(y)) ** 2 for x, y in zip(points[i], points[j], strict=True)
        )
    # Small dyadics usually need very few bits. Defer padding until the final sum.
    total = exponent = 0
    for x, y in zip(points[i], points[j], strict=True):
        if x == y:
            continue
        a, b = x.as_integer_ratio()
        c, d = y.as_integer_ratio()
        bx, by = b.bit_length() - 1, d.bit_length() - 1
        e = max(bx, by)
        delta = (a << (e - bx)) - (c << (e - by))
        if e > exponent:
            total <<= 2 * (e - exponent)
            exponent = e
        total += (delta * delta) << (2 * (exponent - e))
    scale = (
        1074
        if points.dtype.itemsize <= 8
        else -np.finfo(points.dtype).minexp + np.finfo(points.dtype).nmant
    )
    return total << (2 * (int(scale) - exponent))


class _DyadicCache:
    """Lazy, iterator-local integer coordinates for repeated exact comparisons."""

    def __init__(self, points, stats):
        self.points = points
        self.stats = stats
        self.rows = None

    def get(self, i):
        if self.rows is None:
            # For a binary64 value with frexp exponent e, multiplication
            # by 2**(53-e) gives an integer. The guard bounds the common
            # shift by 502 and the largest scaled magnitude by 2**952.
            magnitude = np.abs(self.points)
            smallest = magnitude.min(initial=1.0, where=magnitude != 0)
            self.shift = 53 - int(np.frexp(smallest)[1])
            self.rows = [None] * len(self.points)
            self.stats.dyadic_cache = True
        row = self.rows[i]
        if row is None:
            scaled = np.ldexp(self.points[i], self.shift, dtype=np.float64)
            row = self.rows[i] = tuple(map(int, scaled))
        return row


def _refine(points, i, ids, tied, cache=None) -> None:
    """Sort a connected group. Bound the number of retained arbitrary-size keys."""
    origin = cache.get(i) if cache is not None else None

    def key(j):
        j = int(j)
        if origin is not None:
            return (
                sum((a - b) ** 2 for a, b in zip(origin, cache.get(j), strict=True)),
                j,
            )
        return _exact_squared(points, i, j), j

    # Tiny groups are common. Larger groups use a bounded in-place heapsort.
    if len(ids) <= max(8, len(points) // 128) and points.dtype.itemsize <= 8:
        keys = sorted(map(key, ids))
        for pos, (value, j) in enumerate(keys):
            ids[pos] = j
            if pos:
                tied[pos - 1] = value == keys[pos - 1][0]
        return

    def sift(root, stop):
        while 2 * root + 1 < stop:
            child = 2 * root + 1
            if child + 1 < stop and key(ids[child + 1]) > key(ids[child]):
                child += 1
            if key(ids[root]) >= key(ids[child]):
                break
            ids[root], ids[child] = ids[child], ids[root]
            root = child

    for start in range(len(ids) // 2 - 1, -1, -1):
        sift(start, len(ids))
    for end in range(len(ids) - 1, 0, -1):
        ids[0], ids[end] = ids[end], ids[0]
        sift(0, end)
    for p in range(len(tied)):
        tied[p] = key(ids[p])[0] == key(ids[p + 1])[0]


def _order(points, i, distances, k, guard, stats, cache=None):
    n = len(points)
    if guard is None:
        ids = np.delete(np.arange(n), i)
        tied = np.empty(n - 2, dtype=bool)
        _refine(points, i, ids, tied)
        stats.refined_rows += 1
        stats.refined_candidates += len(ids)
    else:
        distances[i] = np.inf
        if k < n - 1:
            limit = np.partition(distances, k - 1)[k - 1]
            candidates = np.flatnonzero(distances <= limit * guard)
            ids = candidates[np.argsort(distances[candidates], kind="stable")]
        else:
            ids = np.argsort(distances, kind="stable")[:-1]
        sorted_values = distances[ids]
        tied = sorted_values[:-1] == sorted_values[1:]
        if guard > 1:
            ambiguous = (sorted_values[:-1] > 0) & (
                sorted_values[:-1] * guard >= sorted_values[1:]
            )
            if ambiguous.any():
                stats.refined_rows += 1
                edges = np.flatnonzero(np.diff(ambiguous, prepend=False, append=False))
                for start, stop in edges.reshape(-1, 2):
                    _refine(points, i, ids[start : stop + 1], tied[start:stop], cache)
                    stats.refined_candidates += int(stop - start + 1)
    end = k
    while end < len(ids) and tied[end - 1]:
        end += 1
    stats.boundary_tie_rows += int(end > k)
    return RankRow(ids[:end], tied[: end - 1])


def rank_rows(
    points: np.ndarray, k: int, block_rows: int, stats: RankStats | None = None
) -> Iterator[RankRow]:
    """Yield the complete tie at k, even when the caller only wants a prefix."""
    n = len(points)
    if not 1 <= k < n or block_rows < 1:
        raise ValueError("Ranking needs 1 <= k < n and a positive block size")
    if stats is None:
        stats = RankStats()
    for i, distances, guard, cache in _distances(points, block_rows, stats):
        yield _order(points, i, distances, k, guard, stats, cache)
        del distances  # Release the row view before allocating the next tile.


def _distances(points, block_rows, stats):
    n = len(points)
    guard = _guard(points)
    # Leave half of the 64 bytes/cell workspace for tiles and row
    # scratch. Reserve 256 bytes per coordinate and per row for the
    # bounded integers, tuple slots, and conversion scratch.
    cache = None
    if (
        guard is not None
        and guard > 1
        and points.dtype.kind == "f"
        and min(block_rows, n) >= 8 * (points.shape[1] + 1)
    ):
        cache = _DyadicCache(points, stats)
    # Here every term and partial sum is an integer <= 2**53. Only use
    # contiguous float64 inputs so SciPy needs no unplanned coordinate copy.
    stats.integer_grid = (
        guard == 1.0 and points.dtype == np.float64 and points.flags.c_contiguous
    )
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        if guard is None:
            tile = None
        elif stats.integer_grid:
            tile = cdist(points[start:stop], points, metric="sqeuclidean")
        else:
            tile = squared_block(points, start, stop)
        for i in range(start, stop):
            yield i, None if tile is None else tile[i - start], guard, cache
        del tile


@dataclass
class RankQuery:
    """One anchor. Results are aligned with the opposite space's selected IDs."""

    row: RankRow | None
    n: int
    distances: np.ndarray | None = None
    guard: float | None = None
    points: np.ndarray | None = None
    anchor: int = 0
    stats: RankStats | None = None
    cache: _DyadicCache | None = None

    def lookup(self, ids, width, intervals=True):
        """Return index ranks up to width, and optional full tie intervals."""
        row = self.row
        if self.distances is not None:
            if intervals and self.guard == 1 and len(ids) >= 12:
                # The largest requested distance bounds the histogram.
                # Larger distances, including the anchor, share one overflow bin.
                limit = int(self.distances[ids].max())
                if limit <= 2 * self.n:
                    self.stats.histogram_rows += 1
                    return self._histogram(ids, width, limit)
            if len(ids) <= MAX_SELECTED:
                result = self._count(ids, width, intervals)
                if result is not None:
                    self.stats.selected_rows += 1
                    return result
            # A large boundary group or an uncertain comparison needs the
            # exact full ordering, never a rounded rank or a truncated tie.
            self.stats.fallback_rows += 1
            row = _order(
                self.points,
                self.anchor,
                self.distances,
                self.n - 1,
                self.guard,
                self.stats,
                self.cache,
            )
        inverse = row.inverse(self.n)
        ranks = inverse[ids[:width]]
        if not intervals:
            return ranks, None, None
        pos = inverse[ids]
        if not row.tied.any():
            pos = pos.astype(np.int64, copy=False)
            return ranks, pos, pos
        low, high = row.intervals()
        return ranks, low[pos - 1], high[pos - 1]

    def _histogram(self, ids, width, limit):
        bins = np.minimum(self.distances, limit + 1).astype(np.intp)
        cdf = np.bincount(bins)
        targets = bins[ids]
        counts = cdf[targets]
        np.cumsum(cdf, out=cdf)
        high = cdf[targets]
        low = high - counts + 1
        ranks = low[:width].copy()
        for pos, j in enumerate(ids[:width]):
            if counts[pos] > 1:
                ranks[pos] += np.count_nonzero(bins[:j] == bins[j])
        return ranks, low, high

    def _count(self, ids, width, intervals):
        values = self.distances
        exact = self.guard == 1
        upper = values if exact else values * self.guard
        low = np.empty(len(ids), dtype=np.int64)
        high = np.empty_like(low)
        ranks = np.empty(width, dtype=np.int64)
        for pos, j in enumerate(ids):
            v = values[j]
            # Count only certified strict inequalities. For positive
            # non-grid values the uncertainty band must contain just j.
            first = 1 + np.count_nonzero(upper < v)
            if exact or v == 0:
                last = np.count_nonzero(values <= v) if intervals else first
                if pos < width:
                    ranks[pos] = first + np.count_nonzero(values[:j] == v)
            else:
                last = np.count_nonzero(values <= upper[j])
                if first != last:
                    return None
                if pos < width:
                    ranks[pos] = first
            low[pos], high[pos] = first, last
        return ranks, low, high


def rank_queries(points, k, block_rows, stats, *, prefix=True):
    """Stream exact prefixes and evaluate only requested cross-space ranks."""
    n = len(points)
    for i, distances, guard, cache in _distances(points, block_rows, stats):
        if n < 1024 or k > MAX_SELECTED or guard is None:
            yield RankQuery(_order(points, i, distances, n - 1, guard, stats, cache), n)
        else:
            distances[i] = np.inf
            row = (
                _order(points, i, distances, k, guard, stats, cache) if prefix else None
            )
            # A caller's loop variable can outlive the last row of the tile.
            # Keep only that row across the next allocation.
            if (i + 1) % block_rows == 0 or i == n - 1:
                distances = distances.copy()
            yield RankQuery(row, n, distances, guard, points, i, stats, cache)
        del distances


def neighbors(
    points: np.ndarray,
    k: int,
    *,
    block_rows: int | None = None,
    stats: RankStats | None = None,
    with_ranking: bool = False,
):
    n = len(points)
    if not 1 <= k < n:
        raise ValueError("Expected 1 <= k < n")
    if block_rows is None:
        block_rows = max(1, DEFAULT_WORK_BYTES // (n * RANK_CELL_BYTES))
    indices = np.empty((n, k), dtype=compact_index_dtype(n))
    ranking = np.empty((n, n), dtype=indices.dtype) if with_ranking else None
    for i, row in enumerate(
        rank_rows(points, n - 1 if with_ranking else k, block_rows, stats)
    ):
        indices[i] = row.indices[:k]
        if ranking is not None:
            ranking[i] = row.inverse(n)
    return indices, ranking
