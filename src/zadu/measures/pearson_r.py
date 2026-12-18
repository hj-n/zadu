"""Signed Pearson correlation of corresponding unordered pair lengths."""

import numpy.typing as npt
from scipy.spatial.distance import pdist

from zadu.engine.resources import PairStatistics, PairStrategy
from zadu.kernels import PairAccumulator, pearson, pearson_from_statistics
from zadu.kernels.dtm import pair, validate_distances

from .utils.validation import validate_pair


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    distance_matrices: tuple | None = None,
    pair_statistics: PairStatistics | None = None,
) -> dict:
    """Compare distances for i < j, retaining zeros between duplicate rows.

    Pearson (1896), section 4(b). Geng et al. (2005), equation (3).
    Heiser and Lau (2020), Distance Metric Calculations. Requires at
    least three aligned rows and nonconstant distances in both spaces.
    """
    orig, emb = validate_pair(orig, emb, min_samples=3)
    n = len(orig)
    if pair_statistics is not None:
        if distance_matrices is not None:
            raise ValueError("Supply only one Pearson cache")
        if (
            not isinstance(pair_statistics, PairStatistics)
            or pair_statistics.count != n * (n - 1) // 2
        ):
            raise ValueError("Pearson statistics must cover all unordered pairs")
        return {"pearson_r": pearson_from_statistics(pair_statistics)}

    acc = PairAccumulator(needs_stress=False, needs_scale=False)
    matrices = (None, None)
    if distance_matrices is not None:
        matrices = tuple(
            validate_distances(a, n)
            for a in pair(distance_matrices, "distance_matrices")
        )
        for i in range(n - 1):
            acc.update(matrices[0][i, i + 1 :], matrices[1][i, i + 1 :])
        strategy = PairStrategy.DENSE
    else:
        u, v = (pdist(pearson.scaled_points(a)) for a in (orig, emb))
        for start in range(0, len(u), 1 << 18):
            acc.update(u[start : start + (1 << 18)], v[start : start + (1 << 18)])
        strategy = PairStrategy.CONDENSED
    statistics = acc.finalize(strategy=strategy, block_rows=None, chunk_pairs=None)
    statistics = pearson.refine(statistics, orig, emb, matrices)
    return {"pearson_r": pearson_from_statistics(statistics)}
