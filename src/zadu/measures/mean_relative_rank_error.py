"""Directional MRRE preservation scores with index-ordered distance ties."""

from math import lcm

import numpy as np
import numpy.typing as npt

from zadu.engine.resources import RankComparisons

from .utils import knn
from .utils.validation import validate_mrre_options, validate_neighbor_k, validate_pair
from .utils.vectorized import gather_ranks


def _divisor(n: int, k: int, normalization: str) -> tuple[int, int]:
    """Return numerator and common denominator of one anchor's exact divisor.

    Scale all reciprocal ranks by their LCM to compare cuts without rounding.
    Each step moves one rank from the harmonic tail into the reversed prefix.
    This takes a linear number of integer operations, with no table of cuts.
    """
    ranks = range(1, k + 1)
    unit = 1
    for r in ranks:
        unit = lcm(unit, r)
    if normalization == "paper":
        return sum(abs(n + 1 - 2 * r) * (unit // r) for r in ranks), unit

    tail = sum(unit // r for r in ranks)
    best = prefix = 0
    for m in ranks:
        weight = unit // m
        tail -= weight
        prefix += abs(n - 2 * m) * weight
        # The remaining ranks are s = r - m, so each displacement is m.
        best = max(best, prefix + m * tail)
    return best, unit


def _local(opposing, k, divisor):
    """Score ranks in selected-neighbor order with O(n) temporary storage."""
    n = len(opposing)
    numerator, unit = divisor
    if not numerator:  # n=2, k=1: the only non-self rank is always one.
        return np.ones(n)
    scale = numerator / unit
    ranks = np.arange(1, k + 1, dtype=np.float64)
    local = np.empty(n)
    rows = max(1, n // k)
    for start in range(0, n, rows):
        block = opposing[start : start + rows, :k]
        delta = np.subtract(block, ranks, dtype=np.float64)
        np.abs(delta, out=delta)
        delta /= ranks
        local[start : start + rows] = 1 - delta.sum(axis=1) / scale

    # Near cancellation the rounded sum can lie on the wrong side of
    # the divisor. Re-evaluate those rows exactly, preserving signed scores.
    for i in np.flatnonzero(np.abs(local) <= (k + 4) * np.finfo(float).eps):
        loss = sum(
            abs(int(s) - r) * (unit // r) for r, s in enumerate(opposing[i, :k], 1)
        )
        local[i] = (numerator - loss) / numerator
    return local


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    k: int = 20,
    knn_ranking_info: tuple | None = None,
    return_local: bool = False,
    rank_comparisons: RankComparisons | None = None,
    *,
    tie_method: str = "index",
    normalization: str = "theoretical",
) -> tuple | dict:
    """Return MRRE preservation scores for the projected and original lists.

    Select 1 <= k < n neighbors by distance, breaking ties by row index.
    The default divisor is the maximum weighted rank error. Use
    normalization="paper" for the published divisor, which allows negative
    scores. Set return_local=True to also return both pointwise arrays.
    """
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    k = validate_neighbor_k(n, k)
    validate_mrre_options(tie_method, normalization)
    if rank_comparisons is not None:
        if knn_ranking_info is not None:
            raise ValueError("Supply only one index rank cache")
        rx = rank_comparisons.orig_ranks_of_emb
        ry = rank_comparisons.emb_ranks_of_orig
        if any(r.ndim != 2 or r.shape[0] != n or r.shape[1] < k for r in (rx, ry)):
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

    divisor = _divisor(n, k, normalization)
    false = _local(rx, k, divisor)
    missing = _local(ry, k, divisor)
    scores = {"mrre_false": float(false.mean()), "mrre_missing": float(missing.mean())}
    if return_local:
        return scores, {"local_mrre_false": false, "local_mrre_missing": missing}
    return scores


def mrre_computation(
    base_ranking: npt.NDArray,
    target_ranking: npt.NDArray,
    target_knn_indices: npt.NDArray,
    k: int,
    return_local: bool = False,
    *,
    normalization: str = "theoretical",
) -> tuple | float:
    """Compute one direction from the selected neighbors and full index ranks."""
    n = len(target_knn_indices)
    k = validate_neighbor_k(n, k)
    validate_mrre_options("index", normalization)
    selected = target_knn_indices[:, :k]
    if selected.shape != (n, k) or not np.all(
        gather_ranks(target_ranking, selected) == np.arange(1, k + 1)
    ):
        raise ValueError("Neighbor IDs disagree with the supplied ranks")
    local = _local(
        gather_ranks(base_ranking, selected), k, _divisor(n, k, normalization)
    )
    average = float(local.mean())
    return (average, local) if return_local else average
