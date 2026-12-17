"""Chance-corrected neighborhood overlap for both LCMC entry points."""

import numpy.typing as npt

from zadu.measures.utils.vectorized import (
    DEFAULT_MAX_TEMP_BYTES,
    rowwise_intersection_count,
)


def overlap_scores(
    original: npt.NDArray,
    embedded: npt.NDArray,
    *,
    max_block_bytes: int = DEFAULT_MAX_TEMP_BYTES,
) -> tuple[float, npt.NDArray]:
    """Apply the correction to integer counts before the final division."""
    n, k = original.shape
    m = n - 1
    counts = rowwise_intersection_count(
        original, embedded, max_block_bytes=max_block_bytes
    )
    # Each product for a single row is bounded by the size of the ID table.
    # Convert the total to a Python integer before scaling it by m.
    total = int(counts.sum())
    score = (total * m - n * k * k) / (n * k * m)
    local = (counts * m - k * k) / (k * m)
    return score, local
