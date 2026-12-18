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


@njit(cache=True, nogil=True)
def _gather(distances, ids):
    # Check the whole permutation before indirect access. A bounds check
    # per element serializes otherwise independent memory reads.
    if ids.min() < -len(distances) or ids.max() >= len(distances):
        raise IndexError("Pair index is outside the distance vector")
    result = np.empty(len(ids), dtype=distances.dtype)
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


def _bucket_order(distances, low, scale, paired=None):
    n = len(distances)
    if paired is None:
        aligned = np.empty(n, dtype=np.int32)
        values = np.empty_like(distances)
    else:
        # Keep each length and its original-space midrank together so
        # distribution and insertion move just one contiguous record.
        records = np.empty((n, 2), dtype=np.float64)
        values, aligned = records[:, 0], records[:, 1]
    if _distribute(distances, low, scale, paired, aligned, values):
        return aligned, values
    return None


@njit(cache=True, nogil=True)
def _distribute(distances, low, scale, paired, aligned, values):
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

    for i, value in enumerate(distances):
        key = min(int((value - low) * scale), n - 1)
        pos = offsets[key]
        aligned[pos] = i if paired is None else paired[i]
        values[pos] = value
        offsets[key] += 1

    # A distant outlier can put nearly every value in one bucket. Bound
    # the extra work before returning to the general sort on the input.
    remaining = 8 * n
    for i in range(1, n):
        value = values[i]
        if values[i - 1] > value:
            item = aligned[i]
            j = i
            while j and values[j - 1] > value:
                values[j] = values[j - 1]
                aligned[j] = aligned[j - 1]
                j -= 1
                remaining -= 1
                if remaining == 0:
                    return False
            values[j] = value
            aligned[j] = item
    return True


def order(distances, *, paired=None):
    """Return sorted IDs (or aligned midranks), lengths and method.

    Small integral squared lengths are common for image data. A 16-bit
    candidate key permits a cheap stable counting sort. The prefix test
    only decides whether to try it. Certify the *entire* permutation against
    the original lengths before using it, including any colliding keys.
    """
    if paired is not None and paired.shape != distances.shape:
        raise ValueError("Pair ranks and distances must have the same shape")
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
                        return (
                            ids if paired is None else paired[ids],
                            values,
                            "verified_uint16",
                        )
                    del ids, values
        # Each counter and pair ID must fit in int32. Midranks use float64.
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
                    candidate = _bucket_order(distances, low, scale, paired)
                    if candidate is not None:
                        aligned, values = candidate
                        if not np.any(values[1:] < values[:-1]):
                            return aligned, values, "verified_buckets"
                        del aligned, values, candidate
        # A nonnegative native IEEE float has the same order as its
        # unsigned bit pattern. Exclude negative zero along with negatives.
        unsigned = np.uint64 if distances.itemsize == 8 else np.uint32
        ids = np.argsort(distances.view(unsigned))
        return ids if paired is None else paired[ids], distances[ids], "unsigned_bits"

    ids = np.argsort(distances)
    return ids if paired is None else paired[ids], distances[ids], "numpy.argsort"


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
