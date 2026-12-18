import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from zadu.engine.resources import _PlannedPrefix
from zadu.kernels.nd import adjacency
from zadu.kernels.ranking import neighbors

from .pairwise_dist import pairwise_distance_matrix
from .validation import as_finite_2d, validate_index_tie_method, validate_neighbor_k


def _validate_k(points: npt.NDArray, k: int) -> None:
    validate_neighbor_k(points.shape[0], k)


def _validate_distance_matrix(distance_matrix: npt.NDArray) -> npt.NDArray:
    matrix = np.asarray(distance_matrix)
    if matrix.dtype.kind not in "iuf":
        raise TypeError("distance_matrix must contain real distances")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distance_matrix must be square, " f"got shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("distance_matrix must contain only finite values")
    if np.any(matrix < 0):
        raise ValueError("distance_matrix must be non-negative")
    if np.any(np.diag(matrix) != 0) or not np.array_equal(matrix, matrix.T):
        raise ValueError("distance_matrix must be symmetric with zero diagonal")
    return matrix


def _sorted_neighbors_and_ranking(
    distance_matrix: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Sort distances while forcing each sample itself into rank zero."""

    matrix = _validate_distance_matrix(distance_matrix)
    n = len(matrix)
    order = np.argsort(matrix, axis=1, kind="stable")
    rows = np.arange(n)[:, None]
    indices = order[order != rows].reshape(n, n - 1)
    ranking = np.zeros_like(order)
    ranking[rows, indices] = np.arange(1, n)
    return indices, ranking


def knn_from_distance_matrix(distance_matrix: npt.NDArray, k: int) -> npt.NDArray:
    """Return k neighbors from a precomputed distance matrix."""

    matrix = _validate_distance_matrix(distance_matrix)
    validate_neighbor_k(matrix.shape[0], k)
    neighbors, _ = _sorted_neighbors_and_ranking(matrix)
    return neighbors[:, :k]


def knn_with_ranking(
    points: npt.NDArray, k: int, distance_matrix: npt.NDArray | None = None
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Compute the k-nearest neighbors of the points along with the
    rankings of other points based on the distance to each point.
    Omit distance_matrix to rank input coordinates in bounded blocks.
    INPUT:
        ndarray: points: list of points
        int: k: number of nearest neighbors to compute
        ndarray: distance_matrix: pairwise distance matrix (Optional)
    OUTPUT:
        ndarray: knn_indices: k-nearest neighbors of each point
        ndarray: ranking: ranking of other points based on the distance to each point
    """

    points = as_finite_2d(points, "points")
    _validate_k(points, k)

    if distance_matrix is None:
        return neighbors(points, k, with_ranking=True)

    if np.shape(distance_matrix) != (len(points), len(points)):
        raise ValueError("distance_matrix must match points")
    sorted_neighbors, ranking = _sorted_neighbors_and_ranking(distance_matrix)
    knn_indices = sorted_neighbors[:, :k]

    return knn_indices, ranking


def knn(
    points: npt.NDArray, k: int, distance_function: str = "euclidean"
) -> npt.NDArray:
    """
    Compute exact k-nearest neighbors with stable index-based tie handling.
    You can use any distance function supported by SciPy ``cdist`` or specify
    a callable function. Euclidean inputs use the same filtered order as
    the scheduled NumPy backend. Other metrics use their supplied distances.
    INPUT:
        ndarray: points: list of points
        int: k: number of nearest neighbors to compute
        str or callable: distance_function: distance function to use
    OUTPUT:
        ndarray: knn_indices: k-nearest neighbors of each point
    """

    points = as_finite_2d(points, "points")
    _validate_k(points, k)
    if not callable(distance_function) and not isinstance(distance_function, str):
        raise TypeError("distance_function must be a metric name or callable")
    if isinstance(distance_function, str) and distance_function.lower() == "euclidean":
        return neighbors(points, k)[0]
    distance_matrix = pairwise_distance_matrix(points, distance_function)
    return knn_from_distance_matrix(distance_matrix, k)


def snn(
    points: npt.NDArray,
    k: int,
    distance_function: str = "euclidean",
    directed: bool = True,
    knn_indices: npt.NDArray | None = None,
    *,
    weighting: str = "binary",
    tie_method: str = "index",
) -> csr_matrix:
    """Return A @ A.T with a zero diagonal, using the first k neighbors.

    Binary edges have weight 1. Set weighting="rank" to assign k, ..., 1
    in nearest-first order. An undirected union keeps the larger of the two
    reciprocal weights. The 0.5.4 directed helper used rank weights.
    """
    if not isinstance(directed, (bool, np.bool_)):
        raise TypeError("directed must be a boolean")
    if not isinstance(weighting, str):
        raise TypeError("weighting must be a string")
    if weighting not in ("binary", "rank"):
        raise ValueError('weighting must be "binary" or "rank"')
    validate_index_tie_method(tie_method, "SNN")
    points = as_finite_2d(points, "points")
    k = validate_neighbor_k(len(points), k)
    if knn_indices is None:
        ids = knn(points, k, distance_function)
    else:
        ids = checked_prefix(knn_indices, len(points), k)
    graph = adjacency(ids, directed=directed, weighting=weighting)
    shared = graph @ graph.T
    shared.setdiag(0)
    shared.eliminate_zeros()
    return shared


def checked_prefix(
    table, n: int, k: int, *, name: str = "knn_info", points=None
) -> npt.NDArray:
    """Check user-provided IDs and select exactly k, even for a wider table.

    Explicit custom neighborhoods may describe a different distance. Pass
    points when the consumer specifically requires Euclidean index order.
    """
    validate_neighbor_k(n, k)
    array = np.asarray(table)
    if array.ndim != 2 or array.shape[0] != n or not k <= array.shape[1] < n:
        raise ValueError(f"{name} must have n rows and between k and n-1 columns")
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integer IDs")
    if not isinstance(table, _PlannedPrefix):
        if np.any(array >= n) or np.any(array < 0):
            raise ValueError(f"{name} contains out-of-range IDs")
        if np.any(array == np.arange(n)[:, None]):
            raise ValueError(f"{name} contains a self ID")
        if np.any(np.diff(np.sort(array, axis=1), axis=1) == 0):
            raise ValueError(f"{name} contains duplicate IDs")
        if points is not None and not np.array_equal(
            array, knn(points, array.shape[1])
        ):
            raise ValueError(f"{name} does not match Euclidean index order")
    return array[:, :k]


def checked_ranking(info: tuple, n: int, k: int) -> tuple:
    """Validate an explicit order, including full opposing ranks for each row."""
    if len(info) != 4:
        raise ValueError("knn_ranking_info requires IDs and ranks in both spaces")
    output = []
    for ids, ranks in (info[:2], info[2:]):
        prefix = checked_prefix(ids, n, k)
        ranks = np.asarray(ranks)
        if ranks.shape != (n, n) or ranks.dtype.kind not in "iu":
            raise ValueError("Expected an n by n integer rank matrix")
        if np.any(np.diag(ranks) != 0) or not np.all(
            np.sort(ranks, axis=1) == np.arange(n)
        ):
            raise ValueError("Each row must be a rank permutation with self at zero")
        if not np.all(np.take_along_axis(ranks, prefix, axis=1) == np.arange(1, k + 1)):
            raise ValueError("Neighbor IDs disagree with the supplied ranks")
        output.extend((prefix, ranks))
    return tuple(output)
