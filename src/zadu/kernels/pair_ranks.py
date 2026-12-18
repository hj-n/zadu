"""One exact ordering of a condensed distance vector, with average ranks."""

import math

import numpy as np
from numba import config, njit
from scipy.spatial.distance import pdist

from .ranking import can_use_grid_tiles, grid_squared_tiles


def condensed(points):
    """Build the transient distance vector in SciPy's i < j order."""
    grid = grid_condensed(points)
    return pdist(points) if grid is None else grid[0]


def grid_condensed(points, working_bytes=None):
    """Return exact pdist lengths and tile height, or defer to SciPy."""
    n = len(points)
    rows = 128
    if working_bytes is not None:
        # One length-n vector of norms stays live alongside the tile.
        rows = min(rows, working_bytes // (8 * n) - 1)
    if rows < 32 or not can_use_grid_tiles(points):
        return None
    distances = np.empty(n * (n - 1) // 2, dtype=np.float64)
    offset = 0
    for _, tile in grid_squared_tiles(points, rows, triangular=True):
        for j in range(len(tile)):
            tail = tile[j, j + 1 :]
            np.sqrt(tail, out=distances[offset : offset + len(tail)])
            offset += len(tail)
            del tail
        del tile
    return distances, rows


@njit(cache=True, nogil=True)
def _small_squared_order(distances):
    """Stable counting sort for finite, nonnegative lengths <= sqrt(65535)."""
    offsets = np.zeros(65536, dtype=np.int32)
    for value in distances:
        offsets[round(value * value)] += 1
    start = 0
    for i in range(len(offsets)):
        size = offsets[i]
        offsets[i] = start
        start += size

    ids = np.empty(len(distances), dtype=np.int32)
    values = np.empty_like(distances)
    for i, value in enumerate(distances):
        key = round(value * value)
        pos = offsets[key]
        ids[pos] = i
        values[pos] = value
        offsets[key] += 1
    return ids, values


@njit(cache=True, nogil=True, boundscheck=True)
def _gather(distances, ids):
    result = np.empty_like(distances)
    for i in range(len(ids)):
        result[i] = distances[ids[i]]
    return result


def gather(distances, ids):
    """Gather a private vector in original-distance order."""
    if (
        not config.DISABLE_JIT
        and len(distances) == len(ids) >= 524288
        and ids.dtype == np.int32
        and distances.dtype in (np.float32, np.float64)
    ):
        return _gather(distances, ids)
    return distances[ids]


@njit(cache=True, nogil=True)
def _bucket_order(distances, low, scale):
    """Stable distribution followed by bounded, full-precision insertion sort."""
    n = len(distances)
    # Bucket IDs are only hints. Both passes use the same binary64 map,
    # including for float32 input. No distance is rounded for comparison.
    offsets = np.zeros(n, dtype=np.int32)
    for value in distances:
        key = min(int((value - low) * scale), n - 1)
        offsets[key] += 1
    start = 0
    for i in range(n):
        size = offsets[i]
        offsets[i] = start
        start += size

    ids = np.empty(n, dtype=np.int32)
    values = np.empty_like(distances)
    for i, value in enumerate(distances):
        key = min(int((value - low) * scale), n - 1)
        pos = offsets[key]
        ids[pos] = i
        values[pos] = value
        offsets[key] += 1

    # A distant outlier can put nearly every value in one bucket. Bound
    # the extra work before returning to the general sort on the input.
    remaining = 8 * n
    for i in range(1, n):
        value = values[i]
        if values[i - 1] > value:
            index = ids[i]
            j = i
            while j and values[j - 1] > value:
                values[j] = values[j - 1]
                ids[j] = ids[j - 1]
                j -= 1
                remaining -= 1
                if remaining == 0:
                    return None
            values[j] = value
            ids[j] = index
    return ids, values


def order(distances):
    """Return a permutation, the unmodified sorted lengths and the method.

    Small integral squared lengths are common for image data. A 16-bit
    candidate key permits a cheap stable counting sort. The prefix test
    only decides whether to try it. Certify the *entire* permutation against
    the original lengths before using it, including any colliding keys.
    """
    if (
        distances.size >= 65536
        and distances.dtype in (np.float32, np.float64)
        and not np.signbit(distances).any()
    ):
        high = float(distances.max())
        if high <= np.sqrt(65535):
            sample = distances[:128]
            with np.errstate(under="ignore"):
                if np.array_equal(np.sqrt(np.rint(np.square(sample))), sample):
                    if (
                        not config.DISABLE_JIT
                        and 524288 <= distances.size <= np.iinfo(np.int32).max
                        and distances.flags.c_contiguous
                    ):
                        ids, values = _small_squared_order(distances)
                    else:
                        keys = np.square(distances)
                        np.rint(keys, out=keys)
                        ids = np.argsort(keys.astype(np.uint16), kind="stable")
                        del keys
                        values = distances[ids]
                    if not np.any(values[1:] < values[:-1]):
                        return ids, values, "verified_uint16"
                    del ids, values
        # One counter and one pair ID per distance. Both fit in int32.
        if (
            524288 <= distances.size <= np.iinfo(np.int32).max
            and distances.flags.c_contiguous
            and math.isfinite(high)
            and not config.DISABLE_JIT
        ):
            low = float(distances.min())
            if high > low:
                scale = (distances.size - 1) / (high - low)
                if math.isfinite(scale):
                    candidate = _bucket_order(distances, low, scale)
                    if candidate is not None:
                        ids, values = candidate
                        if not np.any(values[1:] < values[:-1]):
                            return ids, values, "verified_buckets"
                        del ids, values, candidate
        # A nonnegative native IEEE float has the same order as its
        # unsigned bit pattern. Exclude negative zero along with negatives.
        unsigned = np.uint64 if distances.itemsize == 8 else np.uint32
        ids = np.argsort(distances.view(unsigned))
        return ids, distances[ids], "unsigned_bits"

    ids = np.argsort(distances)
    return ids, distances[ids], "numpy.argsort"


def midranks(ordered):
    """Average one-based ranks over each exact tie in sorted order."""
    n = ordered.size
    equal = ordered[1:] == ordered[:-1]
    if not equal.any():
        return np.arange(1, n + 1, dtype=np.float64)
    # A group covering [a, b) has ranks a+1 through b, inclusive.
    gaps = np.flatnonzero(~equal)
    edges = np.empty(gaps.size + 2, dtype=np.int64)
    edges[0], edges[-1] = 0, n
    edges[1:-1] = gaps + 1
    del gaps
    averages = (edges[:-1] + edges[1:] + 1) * 0.5
    return np.repeat(averages, np.diff(edges))


def ranks(distances):
    """Return midranks in the input pair order."""
    ids, values, _ = order(distances)
    # order() always returns private storage for the sorted distances.
    result = (
        values if values.dtype == np.float64 else np.empty(len(ids), dtype=np.float64)
    )
    result[ids] = midranks(values)
    return result
