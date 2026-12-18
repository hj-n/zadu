"""Neighbor Dissimilarity (Fujiwara et al., 2023, equation 3)."""

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, issparse

from zadu.engine.resources import NeighborStatistics
from zadu.kernels import nd

from .utils import knn
from .utils.validation import validate_nd_options, validate_neighbor_k, validate_pair


def _counts(table, n, k, mode):
    """Check structural constraints on a supplied binary shared-count matrix."""
    if not issparse(table):
        table = np.asarray(table)
    if table.shape != (n, n):
        raise ValueError("SNN counts must be n by n")
    if table.dtype.kind not in "biuf":
        raise TypeError("SNN counts must be numeric")
    matrix = csr_matrix(table, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    values = matrix.data
    lower = max(0, 2 * k - n)
    upper = min(k, n - 2) if mode == "directed" else n - 2
    if (
        not np.isfinite(values).all()
        or np.any(values != np.floor(values))
        or np.any(values < lower)
        or np.any(values > upper)
        or (lower and matrix.nnz != n * (n - 1))
    ):
        raise ValueError(
            "SNN entries must be valid unscaled binary shared-neighbor counts"
        )
    if matrix.diagonal().any() or (matrix != matrix.T).nnz:
        raise ValueError("SNN counts must be symmetric with zero diagonal")
    return matrix.astype(np.int64)


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    k: int = 20,
    snn_info: tuple | None = None,
    knn_info: tuple | None = None,
    neighbor_statistics: NeighborStatistics | None = None,
    *,
    graph_mode: str = "directed",
    tie_method: str = "index",
) -> dict:
    """Compare binary shared-neighbor counts, excluding the diagonal.

    Each row selects 1 <= k < n neighbors by distance then row index.
    Use graph_mode="undirected" for the 0.5.4 union of outgoing and incoming
    edges. Supply either ordered ID tables or unscaled shared-count matrices
    for the requested mode. Both inputs must follow the same convention.
    """
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    k = validate_neighbor_k(n, k)
    validate_nd_options(graph_mode, tie_method)
    if sum(v is not None for v in (snn_info, knn_info, neighbor_statistics)) > 1:
        raise ValueError("Supply only one ND cache")
    if neighbor_statistics is not None:
        cache = neighbor_statistics.neighbor_dissimilarity
        value = cache.get((k, graph_mode))
        if value is None and graph_mode == "undirected":
            value = cache.get(k)  # Legacy statistics used the union and keyed by k.
        if value is None:
            raise ValueError("ND statistics must cover the requested k and graph_mode")
        return {"neighbor_dissimilarity": float(value)}

    if snn_info is not None:
        if len(snn_info) != 2:
            raise ValueError("snn_info requires two count matrices")
        x, y = (_counts(table, n, k, graph_mode) for table in snn_info)
        sums = nd.signed_sums(x - y)
    else:
        if knn_info is None:
            ix, iy = knn.knn(orig, k), knn.knn(emb, k)
        else:
            if len(knn_info) != 2:
                raise ValueError("knn_info requires two ordered ID tables")
            ix, iy = (knn.checked_prefix(table, n, k) for table in knn_info)
        sums = nd.energies(ix, iy, graph_mode)
    return {"neighbor_dissimilarity": nd.score(sums, k)}
