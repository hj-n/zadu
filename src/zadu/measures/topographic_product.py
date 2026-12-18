"""Topographic Product (Bauer & Pawelzik, 1992, equations 3.3-3.12)."""

import numpy as np
import numpy.typing as npt

from zadu.engine.resources import TopographicProductStatistics, _PlannedPrefix
from zadu.kernels import topographic
from zadu.kernels.dtm import pair, validate_distances
from zadu.kernels.ranking import DEFAULT_WORK_BYTES

from .utils import knn
from .utils.validation import resolve_neighbor_k, validate_pair, validate_topo_ties


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    k: int | None = 20,
    distance_matrices: tuple | None = None,
    knn_info: tuple | None = None,
    topographic_product_statistics: TopographicProductStatistics | None = None,
    *,
    ties: str = "index",
) -> dict:
    """Average signed log products over all rows and prefixes 1 through k.

    Use k=None for all n-1 neighbors. Positive distance ties use ascending
    row index. Each space must have distinct locations.
    """
    validate_topo_ties(ties)
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    k = resolve_neighbor_k(n, k, "full_neighbor")
    if topographic_product_statistics is not None:
        if distance_matrices is not None or (
            knn_info is not None
            and not all(
                isinstance(t, _PlannedPrefix) for t in pair(knn_info, "knn_info")
            )
        ):
            raise ValueError("Supply only one Topographic Product cache")
        stats = topographic_product_statistics
        if not isinstance(stats, TopographicProductStatistics) or stats.n not in (
            None,
            n,
        ):
            raise ValueError(
                "Topographic Product statistics must match the sample count"
            )
        if (
            stats.scores.ndim != 1
            or not k <= stats.scores.size < n
            or not np.isfinite(stats.scores[k - 1])
        ):
            raise RuntimeError(
                "Topographic Product statistics do not contain the requested k"
            )
        return {"topographic_product": float(stats.scores[k - 1])}

    matrices = (None, None)
    if distance_matrices is not None:
        matrices = tuple(
            validate_distances(d, n, allow_zero=True)
            for d in pair(distance_matrices, "distance_matrices")
        )
    if knn_info is not None:
        # Custom IDs may accompany an explicit non-Euclidean distance matrix.
        a, b = (
            knn.checked_prefix(
                ids, n, k, points=data if distance_matrices is None else None
            )
            for ids, data in zip(pair(knn_info, "knn_info"), (orig, emb), strict=True)
        )
    elif distance_matrices is None:
        a, b = knn.knn(orig, k), knn.knn(emb, k)
    else:
        a, b = (knn.knn_from_distance_matrix(d, k) for d in matrices)

    row_bytes = 16 * k * (max(orig.shape[1], emb.shape[1]) + 5)
    scores = topographic.scores(
        orig, emb, a, b, max(1, DEFAULT_WORK_BYTES // row_bytes), matrices=matrices
    )
    return {"topographic_product": float(scores[k - 1])}
