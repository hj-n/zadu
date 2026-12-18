"""Neighborhood Hit in the projection (Paulovich et al., 2008, section 4.2)."""

import numpy as np
import numpy.typing as npt

from .utils import knn
from .utils.validation import (
    as_finite_2d,
    validate_index_tie_method,
    validate_labels,
    validate_neighbor_k,
)
from .utils.vectorized import iter_row_blocks


def _hit_counts(label: npt.NDArray, indices: npt.NDArray) -> npt.NDArray:
    """Count matching labels without materializing the full label table."""
    n, k = indices.shape
    counts = np.empty(n, dtype=np.intp)
    for block in iter_row_blocks(n, k * (label.itemsize + 1)):
        matches = label[indices[block]] == label[block, None]
        counts[block] = np.count_nonzero(matches, axis=1)
    return counts


def measure(
    emb: npt.NDArray,
    label: npt.NDArray,
    k: int = 20,
    knn_info: tuple | npt.NDArray | None = None,
    knn_emb_info: tuple | npt.NDArray | None = None,
    return_local: bool = False,
    *,
    tie_method: str = "index",
) -> tuple | dict:
    """Return the fraction of projected neighbors with the anchor's label.

    Use 1 <= k < n and one label per row. Exclude only the anchor and break
    equal distances by row index. A supplied neighbor table must follow that
    order. Only its first k columns contribute. For an (original, embedded)
    pair, only the embedded table is used. Set return_local=True for per-row
    fractions as well as the global score.
    """
    emb = as_finite_2d(emb, "emb")
    n = len(emb)
    label = validate_labels(label, n)
    k = validate_neighbor_k(n, k)
    validate_index_tie_method(tie_method, "NH")

    if knn_info is not None and knn_emb_info is not None:
        raise ValueError("Provide only one of knn_info or knn_emb_info")

    table = knn_info if knn_info is not None else knn_emb_info
    if table is None:
        indices = knn.knn(emb, k)
    else:
        if isinstance(table, tuple):
            if len(table) != 2:
                raise ValueError("Expected an (original, embedded) pair of ID tables")
            table = table[1]
        indices = knn.checked_prefix(table, n, k, points=emb)

    counts = _hit_counts(label, indices)
    scores = {"neighborhood_hit": int(counts.sum()) / (n * k)}
    if return_local:
        return scores, {"local_neighborhood_hit": counts / k}
    return scores
