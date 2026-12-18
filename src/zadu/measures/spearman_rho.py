"""Spearman correlation of corresponding unordered distance pairs."""

import math

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from zadu.engine.resources import OrderedPairStatistics
from zadu.kernels import spearman
from zadu.kernels.dtm import pair, validate_distances
from zadu.kernels.pearson import scaled_points

from .utils.validation import validate_pair


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    distance_matrices: tuple | None = None,
    ordered_pair_statistics: OrderedPairStatistics | None = None,
) -> dict:
    """Rank each space's distances for i < j, averaging exact ties.

    Return the signed correlation of the ranks. Requires three or more
    aligned rows and nonconstant computed distances in each space.
    """
    orig, emb = validate_pair(orig, emb, min_samples=3)
    n = len(orig)
    if ordered_pair_statistics is not None:
        if distance_matrices is not None:
            raise ValueError("Supply only one Spearman cache")
        if (
            not isinstance(ordered_pair_statistics, OrderedPairStatistics)
            or ordered_pair_statistics.pair_count != n * (n - 1) // 2
        ):
            raise ValueError("Spearman statistics must cover all unordered pairs")
        rho = ordered_pair_statistics.spearman_rho
        if rho is None:
            raise RuntimeError("Ordered pair statistics do not contain Spearman rho")
        if not math.isfinite(rho) or abs(rho) > 1:
            raise ValueError("Invalid Spearman correlation outside [-1, 1]")
        return {"spearman_rho": float(rho)}
    if distance_matrices is None:
        u, v = (pdist(scaled_points(a)) for a in (orig, emb))
    else:
        upper = np.triu_indices(n, k=1)
        u, v = (
            validate_distances(a, n)[upper]
            for a in pair(distance_matrices, "distance_matrices")
        )
    spearman.validate_distances(u)
    spearman.validate_distances(v)
    rho = spearman.correlation(rankdata(u), rankdata(v))
    return {"spearman_rho": rho}
