"""Scale-Normalized Stress (Smelser et al., 2024, Eq. 4)."""

import math

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import pdist

from zadu.engine.resources import PairStatistics, PairStrategy
from zadu.kernels import PairAccumulator, scale_normalized_stress_from_statistics
from zadu.kernels.dtm import pair, validate_distances
from zadu.kernels.stress import fit, point_exponent, repair_short_lengths, scale_points

from .utils.validation import validate_pair


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    distance_matrices: tuple | None = None,
    pair_statistics: PairStatistics | None = None,
) -> dict:
    """Minimize normalized Stress over one positive projection scale.

    Use every unordered pair, including zeros between distinct rows.
    Both spaces must have positive distance energy and a positive dot product.
    """
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    if pair_statistics is not None:
        if distance_matrices is not None:
            raise ValueError("Supply only one Scale-Normalized Stress cache")
        if (
            not isinstance(pair_statistics, PairStatistics)
            or pair_statistics.count != n * (n - 1) // 2
        ):
            raise ValueError(
                "Scale-Normalized Stress statistics must cover all unordered pairs"
            )
        return {
            "scale_normalized_stress": scale_normalized_stress_from_statistics(
                pair_statistics
            )
        }

    if distance_matrices is None:

        def lengths(data):
            points = scale_points(data, point_exponent(data))
            return repair_short_lengths(pdist(points), points)

        u, v = lengths(orig), lengths(emb)

        def blocks():
            for i in range(0, len(u), 1 << 18):
                yield u[i : i + (1 << 18)], v[i : i + (1 << 18)]

        strategy = PairStrategy.CONDENSED
    else:
        a, b = (
            validate_distances(d, n)
            for d in pair(distance_matrices, "distance_matrices")
        )
        # Test the original support even if the normalized product underflows.
        if not any(
            np.any((a[i, i + 1 :] > 0) & (b[i, i + 1 :] > 0)) for i in range(n - 1)
        ):
            raise ValueError(
                "Scale-normalized stress requires a positive distance dot product"
            )
        ex, ey = (math.frexp(float(d.max()))[1] for d in (a, b))

        def blocks():
            for i in range(n - 1):
                with np.errstate(under="ignore"):
                    left = np.ldexp(a[i, i + 1 :], -ex)
                    right = np.ldexp(b[i, i + 1 :], -ey)
                yield left, right

        strategy = PairStrategy.DENSE

    acc = PairAccumulator(needs_stress=False, needs_pearson=False)
    for x, y in blocks():
        acc.update(x, y)
    stats = acc.finalize(strategy=strategy, block_rows=None, chunk_pairs=None)
    if distance_matrices is not None and stats.sum_product == 0:
        # Positive support was checked before scaling. A product too
        # small to represent cannot change the rounded score from one.
        return {"scale_normalized_stress": 1.0}
    return {"scale_normalized_stress": fit(stats, blocks())}
