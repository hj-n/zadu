"""Weighted shared neighbors, stable directed losses and SnC registrations."""

import numpy as np

from .nd import adjacency

# A worker may hold dense sampled submatrices, triangular indices, sums,
# normalized losses and local registration indices during one draw.
ITERATION_BYTES_PER_CELL = 128
GRAPH_BYTES_PER_CELL = 40


def weighted_snn(ids, legacy):
    graph = adjacency(ids, directed=True, weighting="rank")
    if legacy:
        k = ids.shape[1]
        if k * (k + 1) ** 2 > np.iinfo(np.int64).max:
            raise OverflowError("SnC rank product may exceed int64")
        graph.data += 1
    shared = (graph @ graph.T).tocsr()
    shared.setdiag(0)
    shared.eliminate_zeros()
    return shared


def block_sums(graph, ids, starts):
    """Sum the integer dot products in each cross-cluster block."""
    data = graph[ids][:, ids].toarray()
    if int(data.max()) * len(ids) ** 2 > np.iinfo(np.int64).max:
        data = data.astype(object)
    return np.add.reduceat(np.add.reduceat(data, starts, axis=0), starts, axis=1)


def relative_loss(x, y, mx, my, weight, alpha, *, observed=False):
    """Scale the positive reciprocal difference before aggregating."""
    # u=x/(mx*w), v=y/(my*w). Decide v>u before either division.
    if (
        max(int(x.max(initial=0)) * my, int(y.max(initial=0)) * mx)
        > np.iinfo(np.int64).max
    ):
        x, y = x.astype(object), y.astype(object)
    cross = y * mx - x * my
    positive = cross > 0
    loss = np.zeros(x.shape)
    if np.any(positive):
        w = weight if np.isscalar(weight) else weight[positive]
        u = x[positive].astype(float) / mx / w
        v = y[positive].astype(float) / my / w
        gap = cross[positive].astype(float) / mx / my / w
        # Arrange factors so neither large reciprocals nor alpha**2 are needed.
        # For observed normalization the same multiplier cancels from
        # numerator and peak. Keep both away from subnormal rounding.
        unit = max(alpha, 2.0**-800) if observed else alpha
        loss[positive] = gap * ((1 + alpha) / (alpha + v)) * (unit / (alpha + u))
    return loss, positive


def observed_scales(raw, emb, mx, my, alpha):
    """Largest point losses in both directions. The diagonal contributes zero."""
    peaks = [0.0, 0.0]
    n = raw.shape[0]
    # Keep temporary storage bounded even for high-density graphs.
    step = max(1, min(128, n // 8, 262144 // n))
    for start in range(0, n, step):
        a_block, b_block = raw[start : start + step], emb[start : start + step]
        if (a_block.nnz + b_block.nnz) * 8 < a_block.shape[0] * n:
            # Only pairs present in at least one graph can change.
            row, col = a_block.maximum(b_block).nonzero()
            if not len(row):
                continue
            x, y = (np.asarray(g[row, col]).ravel() for g in (a_block, b_block))
        else:
            x, y = a_block.toarray(), b_block.toarray()
        for i, (a, b, m, p) in enumerate(((x, y, mx, my), (y, x, my, mx))):
            loss, _ = relative_loss(a, b, m, p, 1, alpha, observed=True)
            peaks[i] = max(peaks[i], float(loss.max()))
    return peaks


class Registrations:
    """Accumulate each unordered point pair once per draw, then average repeats."""

    def __init__(self, n):
        self.n = n
        # Pack small triangles. Above 4096 rows allocate only touched rows.
        # Neither path stores the diagonal or duplicates symmetric pairs.
        self.rows = {}
        self.packed = None
        if n <= 4096:
            size = n * (n - 1) // 2
            self.packed = np.zeros(size), np.zeros(size, dtype=np.int64)

    def add(self, ids, groups, contributions, include):
        # IDs are unique. Select one orientation independently of cluster order.
        i, j = np.tril_indices(len(ids), -1)
        keep = include[groups[i], groups[j]]
        i, j = i[keep], j[keep]
        value = contributions[groups[i], groups[j]]
        high = np.maximum(ids[i], ids[j])
        low = np.minimum(ids[i], ids[j])
        if self.packed is not None:
            pos = high * (high - 1) // 2 + low
            sums, counts = self.packed
            sums[pos] += value
            counts[pos] += 1
            return
        order = np.argsort(high, kind="stable")
        for idx in np.split(order, np.flatnonzero(np.diff(high[order])) + 1):
            if not idx.size:
                continue
            row = int(high[idx[0]])
            if row not in self.rows:
                self.rows[row] = (np.zeros(row), np.zeros(row, dtype=np.int64))
            sums, counts = self.rows[row]
            sums[low[idx]] += value[idx]
            counts[low[idx]] += 1

    def finish(self):
        strength = np.zeros(self.n)
        observations = np.zeros(self.n, dtype=np.int64)
        if self.packed is not None:
            for i in range(1, self.n):
                row = slice(i * (i - 1) // 2, i * (i + 1) // 2)
                self.rows[i] = self.packed[0][row], self.packed[1][row]
        correction = np.zeros(self.n)
        for i in sorted(self.rows):
            sums, counts = self.rows[i]
            np.divide(sums, counts, out=sums, where=counts != 0)
            strength[i] = sums.sum()
            # Each lower-index partner receives one update per row. Compensate
            # this long sum so small contributions survive large earlier ones.
            increment = sums - correction[:i]
            updated = strength[:i] + increment
            correction[:i] = (updated - strength[:i]) - increment
            strength[:i] = updated
            observations[i] += counts.sum()
            observations[:i] += counts
        return strength, observations
