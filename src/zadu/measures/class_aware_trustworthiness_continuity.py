import numpy.typing as npt

from zadu.engine.resources import RankComparisons

from .trustworthiness_continuity import _maximum, _measure, _penalty
from .utils.validation import validate_labels, validate_pair
from .utils.vectorized import gather_ranks


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    label: npt.NDArray,
    k: int = 20,
    knn_ranking_info: tuple | None = None,
    return_local: bool = False,
    rank_comparisons: RankComparisons | None = None,
    *,
    tie_method: str = "expected",
    tnc_penalties: npt.NDArray | None = None,
) -> tuple | dict:
    """Score cross-class gains and same-class losses among all neighbors.

    Use 1 <= k <= n-2 and at least two classes. Shared tie priorities are
    averaged by default. Choose tie_method="index" for row ID priority or
    precomputed index ranks. Labels filter penalties after ranking.
    """
    orig, emb = validate_pair(orig, emb)
    labels = validate_labels(label, len(orig), min_classes=2)
    return _measure(
        orig,
        emb,
        k,
        knn_ranking_info,
        return_local,
        rank_comparisons,
        tie_method,
        tnc_penalties,
        labels,
    )


def ca_tnc_computation(
    base_knn_indices: npt.NDArray,
    base_ranking: npt.NDArray,
    target_knn_indices: npt.NDArray,
    label: npt.NDArray,
    k: int,
    type_description: str,
    return_local: bool = False,
) -> npt.NDArray | tuple:
    """
    Core computation of class-aware trustworthiness and continuity
    """

    if type_description not in {"false", "missing"}:
        raise ValueError("type should be 'false' or 'missing'")

    ranks = gather_ranks(base_ranking, target_knn_indices)
    penalty = _penalty(
        ranks, k, target_knn_indices, label, same=type_description == "missing"
    )
    local = 1 - penalty / _maximum(len(base_knn_indices), k)
    average = float(local.mean())
    return (average, local) if return_local else average
