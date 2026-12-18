"""One exact ordering of a condensed distance vector, with average ranks."""

import numpy as np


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
        if distances.max() <= np.sqrt(65535):
            sample = distances[:128]
            with np.errstate(under="ignore"):
                if np.array_equal(np.sqrt(np.rint(np.square(sample))), sample):
                    keys = np.square(distances)
                    np.rint(keys, out=keys)
                    ids = np.argsort(keys.astype(np.uint16), kind="stable")
                    del keys
                    values = distances[ids]
                    if not np.any(values[1:] < values[:-1]):
                        return ids, values, "verified_uint16"
                    del ids, values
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
    # Advanced indexing in order() already made a private copy.
    result = (
        values if values.dtype == np.float64 else np.empty(len(ids), dtype=np.float64)
    )
    result[ids] = midranks(values)
    return result
