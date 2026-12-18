"""Local Continuity Meta-Criteria (Chen and Buja, 2009, equation 10)."""

import numpy as np
import numpy.typing as npt

from zadu.engine.resources import NeighborStatistics
from zadu.kernels.lcmc import overlap_scores

from .utils import knn
from .utils.validation import (
    validate_index_tie_method,
    validate_neighbor_k,
    validate_pair,
)


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    k: int = 20,
    knn_info: tuple | None = None,
    return_local: bool = False,
    neighbor_statistics: NeighborStatistics | None = None,
    *,
    tie_method: str = "index",
) -> tuple | dict:
    """Return shared-neighbor fractions minus the chance baseline k/(n-1).

    Select 1 <= k < n neighbors, excluding self and resolving ties by row
    index. For supplied ID tables use their first k columns. Negative scores
    indicate less overlap than expected by chance. Set return_local=True to
    include one score per anchor in input order.
    """
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    k = validate_neighbor_k(n, k)
    validate_index_tie_method(tie_method, "LCMC")
    if neighbor_statistics is not None:
        if knn_info is not None:
            raise ValueError("Supply only one LCMC cache")
        local = neighbor_statistics.local_lcmc.get(k)
        if local is None or local.shape != (n,):
            raise ValueError("LCMC statistics must cover n rows at the requested k")
        score = neighbor_statistics.global_lcmc.get(k)
        if score is None:  # Older precomputed statistics stored only local scores.
            score = float(np.mean(local))
    else:
        if knn_info is None:
            ix, iy = knn.knn(orig, k), knn.knn(emb, k)
        else:
            if len(knn_info) != 2:
                raise ValueError("knn_info requires original and embedded ID tables")
            ix, iy = (knn.checked_prefix(table, n, k) for table in knn_info)
        score, local = overlap_scores(ix, iy)

    scores = {"lcmc": score}
    if return_local:
        return scores, {"local_lcmc": local}
    return scores
