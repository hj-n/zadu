"""Binary shared-neighbor differences, with bounded sparse product blocks."""

import math

import numpy as np
from scipy.sparse import csr_matrix

from zadu.measures.utils.vectorized import DEFAULT_MAX_TEMP_BYTES

NEIGHBOR_PRODUCT_BYTES_PER_CELL = 48


def adjacency(indices, *, directed: bool, weighting: str = "binary") -> csr_matrix:
    """Build A from ordered outgoing IDs. The union keeps the larger weight."""
    n, k = indices.shape
    if weighting == "rank":
        # Bound each entry of A @ A.T, including incoming edges in the union.
        limit = k * (k + 1) * (2 * k + 1) // 6 if directed else (n - 1) * k * k
        if limit > np.iinfo(np.int64).max:
            raise OverflowError("Rank-weighted SNN product may exceed int64")
        data = np.tile(np.arange(k, 0, -1, dtype=np.int64), n)
    elif weighting == "binary":
        dtype = np.int32 if n <= np.iinfo(np.int32).max else np.int64
        data = np.ones(n * k, dtype=dtype)
    else:
        raise ValueError('weighting must be "binary" or "rank"')
    graph = csr_matrix(
        (data, indices.ravel(), np.arange(0, n * k + 1, k)), shape=(n, n)
    )
    return graph if directed else graph.maximum(graph.T).tocsr()


def _squares(values) -> int:
    """Accumulate squared, signed integer differences without int64 wrap."""
    if not values.size:
        return 0
    bound = max(abs(int(values.min())), abs(int(values.max())))
    if bound * bound * values.size > np.iinfo(np.int64).max:
        return sum(int(v) ** 2 for v in values)
    wide = values.astype(np.int64, copy=False)
    return int(wide @ wide)


def signed_sums(delta, start: int = 0) -> tuple[int, int]:
    """Separate the two signs of X minus Y, ignoring the global diagonal."""
    rows = np.repeat(np.arange(start, start + delta.shape[0]), np.diff(delta.indptr))
    values = delta.data[delta.indices != rows]
    return _squares(values[values > 0]), _squares(values[values < 0])


def energies(ix, iy, mode: str, *, block_rows: int | None = None) -> tuple[int, int]:
    """Reduce both triangles of X @ X.T - Y @ Y.T without keeping full products."""
    n, k = ix.shape
    if k == n - 1:
        return 0, 0
    directed = mode == "directed"
    x = adjacency(ix, directed=directed)
    y = adjacency(iy, directed=directed)
    xt = x.T.tocsr() if directed else x
    yt = y.T.tocsr() if directed else y
    if block_rows is None:
        block_rows = max(
            1, DEFAULT_MAX_TEMP_BYTES // (NEIGHBOR_PRODUCT_BYTES_PER_CELL * n)
        )
    pos = neg = 0
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        delta = x[start:stop] @ xt - y[start:stop] @ yt
        p, m = signed_sums(delta, start)
        pos += p
        neg += m
        del delta
    return pos, neg


def score(sums: tuple[int, int], k: int) -> float:
    """Normalize once after reducing each sign to a Python integer."""
    return math.sqrt(max(sums)) / k
