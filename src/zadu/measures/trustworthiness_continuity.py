import numpy as np
import numpy.typing as npt

from zadu.engine.resources import RankComparisons
from zadu.kernels.tnc import expected_penalties

from .utils import knn
from .utils.validation import validate_pair, validate_tnc_k, validate_tnc_tie_method
from .utils.vectorized import gather_ranks


def _maximum(n: int, k: int) -> int:
    """Sum the largest min(k,n-1-k) positive rank excesses."""
    if 2 * k < n:
        return k * (2 * n - 3 * k - 1) // 2
    return (n - k) * (n - k - 1) // 2


def _penalty(ranks, k, ids=None, labels=None, *, same=False):
    # Bound temporary storage even for k near n. Cast before subtracting
    # because validated integer cache inputs may be unsigned.
    result = np.empty(len(ranks), dtype=np.int64)
    rows = max(1, len(ranks) // k)
    for start in range(0, len(ranks), rows):
        block = ranks[start : start + rows, :k]
        excess = np.subtract(block, k, dtype=np.int64)
        np.maximum(excess, 0, out=excess)
        if labels is not None:
            candidates = ids[start : start + rows, :k]
            matches = labels[candidates] == labels[start : start + rows, None]
            excess[~matches if same else matches] = 0
        result[start : start + rows] = excess.sum(axis=1)
    return result


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    k: int = 20,
    knn_ranking_info: tuple | None = None,
    return_local: bool = False,
    rank_comparisons: RankComparisons | None = None,
    *,
    tie_method: str = "expected",
    tnc_penalties: npt.NDArray | None = None,
) -> tuple | dict:
    """Score neighborhoods at 1 <= k <= n-2, optionally returning local scores.

    The default averages penalties over a shared tie order in both spaces.
    Use tie_method="index" to resolve ties by row ID or supply rank caches.
    """
    orig, emb = validate_pair(orig, emb)
    return _measure(
        orig,
        emb,
        k,
        knn_ranking_info,
        return_local,
        rank_comparisons,
        tie_method,
        tnc_penalties,
    )


def _measure(
    orig,
    emb,
    k,
    knn_ranking_info,
    return_local,
    rank_comparisons,
    tie_method,
    tnc_penalties,
    labels=None,
):
    """Shared scoring path for ordinary and class-aware T&C."""
    n = len(orig)
    k = validate_tnc_k(n, k)
    validate_tnc_tie_method(tie_method)
    if tie_method == "expected":
        if knn_ranking_info is not None or rank_comparisons is not None:
            raise ValueError(
                'Rank caches lack tie intervals. Use tie_method="index" or omit them.'
            )
        if tnc_penalties is None:
            if labels is None:
                tnc_penalties = expected_penalties(orig, emb, (k,))[0]
            else:
                tnc_penalties = expected_penalties(
                    orig, emb, (), ca_ks=(k,), labels=labels
                )[0]
        elif np.shape(tnc_penalties) != (2, n):
            raise ValueError("Expected T&C penalties must have shape (2, n)")
        trust, cont = tnc_penalties
    else:
        if tnc_penalties is not None:
            raise ValueError('Expected penalties require tie_method="expected"')
        if rank_comparisons is not None:
            if knn_ranking_info is not None:
                raise ValueError("Supply only one index rank cache")
            rx = rank_comparisons.orig_ranks_of_emb
            ry = rank_comparisons.emb_ranks_of_orig
            ix, iy = rank_comparisons.orig_indices, rank_comparisons.emb_indices
            if any(
                r.ndim != 2 or r.shape[0] != n or r.shape[1] < k
                for r in (rx, ry, ix, iy)
            ):
                raise ValueError(
                    "Rank comparisons must cover n rows and at least k neighbors"
                )
        else:
            if knn_ranking_info is None:
                ix, x = knn.knn_with_ranking(orig, k)
                iy, y = knn.knn_with_ranking(emb, k)
            else:
                ix, x, iy, y = knn.checked_ranking(knn_ranking_info, n, k)
            rx, ry = gather_ranks(x, iy), gather_ranks(y, ix)
        trust = _penalty(rx, k, iy, labels, same=False)
        cont = _penalty(ry, k, ix, labels, same=True)

    maximum = _maximum(n, k)
    t = 1 - trust / maximum
    c = 1 - cont / maximum
    prefix = "ca_" if labels is not None else ""
    scores = {
        prefix + "trustworthiness": float(t.mean()),
        prefix + "continuity": float(c.mean()),
    }
    if return_local:
        return scores, {
            "local_" + prefix + "trustworthiness": t,
            "local_" + prefix + "continuity": c,
        }
    return scores


def tnc_computation(
    base_knn_indices: npt.NDArray,
    base_ranking: npt.NDArray,
    target_knn_indices: npt.NDArray,
    k: int,
    return_local: bool = False,
) -> tuple | float:
    """Compute one direction from 1-based index ranks."""
    ranks = gather_ranks(base_ranking, target_knn_indices)
    local = 1 - _penalty(ranks, k) / _maximum(len(base_knn_indices), k)
    average = float(local.mean())
    return (average, local) if return_local else average
