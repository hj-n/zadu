"""Normalized Stress in matching distance units (Smelser et al., 2024, Eq. 2)."""

import numpy.typing as npt
from scipy.spatial.distance import pdist

from zadu.engine.resources import PairStatistics, PairStrategy
from zadu.kernels import PairAccumulator, stress_from_statistics
from zadu.kernels.dtm import pair, validate_distances
from zadu.kernels.stress import point_exponent, repair_short_lengths, scale_points

from .utils.validation import validate_pair


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    distance_matrices: tuple | None = None,
    pair_statistics: PairStatistics | None = None,
) -> dict:
    """Return the norm of pair length errors divided by the input norm.

    Count each pair i < j once. A collapsed projection scores one, while
    a collapsed original makes the score undefined.
    """
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    if pair_statistics is not None:
        if distance_matrices is not None:
            raise ValueError("Supply only one Stress cache")
        if (
            not isinstance(pair_statistics, PairStatistics)
            or pair_statistics.count != n * (n - 1) // 2
        ):
            raise ValueError("Stress statistics must cover all unordered pairs")
        return {"stress": stress_from_statistics(pair_statistics)}

    if distance_matrices is None:
        units = point_exponent(orig), point_exponent(emb)

        def lengths(a, e):
            points = scale_points(a, e)
            return repair_short_lengths(pdist(points), points)

        u, v = lengths(orig, units[0]), lengths(emb, units[1])
        acc = PairAccumulator(
            needs_pearson=False, needs_scale=False, distance_exponents=units
        )
        for i in range(0, len(u), 1 << 18):
            acc.update(u[i : i + (1 << 18)], v[i : i + (1 << 18)])
        strategy = PairStrategy.CONDENSED
    else:
        a, b = (
            validate_distances(d, n, allow_zero=True)
            for d in pair(distance_matrices, "distance_matrices")
        )
        acc = PairAccumulator(needs_pearson=False, needs_scale=False)
        for i in range(n - 1):
            acc.update(a[i, i + 1 :], b[i, i + 1 :])
        strategy = PairStrategy.DENSE
    statistics = acc.finalize(strategy=strategy, block_rows=None, chunk_pairs=None)
    return {"stress": stress_from_statistics(statistics)}
