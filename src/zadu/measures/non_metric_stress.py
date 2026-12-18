"""Non-Metric Stress (Kruskal, 1964, Stress-1 and section 8 on ties)."""

import math

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import pdist

from zadu.engine.resources import OrderedPairStatistics
from zadu.kernels import isotonic, pair_ranks, stress
from zadu.kernels.dtm import pair, validate_distances

from .utils.validation import validate_nm_ties, validate_pair


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    distance_matrices: tuple | None = None,
    ordered_pair_statistics: OrderedPairStatistics | None = None,
    *,
    ties: str = "secondary",
) -> dict:
    """Return the relative residual from a nondecreasing fit of projected lengths.

    Secondary ties share a fitted length for all equal original distances.
    Primary ties impose order only between strictly different input distances.
    Each pair of distinct rows contributes once, including coincident points.
    """
    validate_nm_ties(ties)
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    if ordered_pair_statistics is not None:
        if distance_matrices is not None:
            raise ValueError("Supply only one Non-Metric Stress cache")
        stats = ordered_pair_statistics
        if (
            not isinstance(stats, OrderedPairStatistics)
            or stats.pair_count != n * (n - 1) // 2
        ):
            raise ValueError(
                "Non-Metric Stress statistics must cover all unordered pairs"
            )
        value = stats.non_metric_stress if ties == "secondary" else stats.primary_stress
        if value is None:
            raise RuntimeError(
                f"Ordered pair statistics do not contain {ties} Non-Metric Stress"
            )
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid Non-Metric Stress score")
        return {"non_metric_stress": float(value)}

    if distance_matrices is None:

        def lengths(data):
            points = stress.scale_points(data, stress.point_exponent(data))
            return stress.repair_short_lengths(pdist(points), points)

        u, v = lengths(orig), lengths(emb)
    else:
        upper = np.triu_indices(n, k=1)
        u, v = (
            validate_distances(d, n)[upper]
            for d in pair(distance_matrices, "distance_matrices")
        )
    order, ordered, _ = pair_ranks.order(u)
    scores, _ = isotonic.scores(ordered, v[order], (ties,))
    return {"non_metric_stress": scores[ties]}
