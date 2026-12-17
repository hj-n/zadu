"""CADI sampling, stable angles and the full eligible-triplet mean."""

from math import fsum

import numpy as np
from numba import njit


def layout(labels):
    """Stable class blocks and cumulative counts of eligible triples."""
    _, codes, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    ids = np.argsort(codes.ravel(), kind="stable")
    offsets = sizes.cumsum() - sizes
    eligible = np.flatnonzero(sizes >= 2)
    if not len(eligible):
        raise ValueError("CADI requires at least one class with two endpoints")
    n = len(labels)
    counts = [(n - m) * (m * (m - 1) // 2) for m in sizes.tolist()]
    if sum(counts) > np.iinfo(np.int64).max:
        raise OverflowError("CADI triplet count exceeds int64")
    return ids, sizes, offsets, eligible, np.cumsum(counts, dtype=np.int64)


@njit
def draw(blocks, rng, legacy):
    ids, sizes, offsets, eligible, mass = blocks
    if legacy:
        return _legacy_triplet(offsets, eligible, ids, sizes, rng)
    # Choose the endpoint class proportional to (n-m) * binom(m,2).
    b = np.searchsorted(mass, rng.integers(0, mass[-1]), side="right")
    m, start = sizes[b], offsets[b]
    # Skip the entire endpoint block when choosing the anchor.
    i = rng.integers(0, len(ids) - m)
    if i >= start:
        i += m
    j = rng.integers(0, m)
    k = rng.integers(0, m - 1)
    if k >= j:
        k += 1
    return ids[i], ids[start + j], ids[start + k]


@njit
def sampled(x, y, blocks, rng, count, legacy):
    undefined = 0.0 if legacy else 1.0
    total = correction = 0.0
    for _ in range(count):
        i, j, k = draw(blocks, rng, legacy)
        diff = _get_cosine(x, i, j, k, undefined) - _get_cosine(y, i, j, k, undefined)
        term = diff * diff
        if legacy:
            total += term
        else:
            increment = term - correction
            updated = total + increment
            correction = (updated - total) - increment
            total = updated
    return total / (4.0 * count)


@njit
def _legacy_triplet(
    offsets,
    valid_clusterB_idxs,
    flat,
    cluster_sizes,
    rng: np.random.Generator,
):
    n_clusters = offsets.shape[0]
    n_validB = valid_clusterB_idxs.shape[0]

    # Sample cluster B first, then choose A uniformly from every other cluster.
    # This avoids rejection-sampling forever when only one cluster is eligible
    # for B (because it is the only cluster with at least two members).
    cB = valid_clusterB_idxs[rng.integers(0, n_validB)]
    cA = rng.integers(0, n_clusters - 1)
    if cA >= cB:
        cA += 1

    # Sample members
    sizeA = cluster_sizes[cA]
    sizeB = cluster_sizes[cB]

    offA = offsets[cA]
    offB = offsets[cB]

    x_idx = flat[offA + rng.integers(0, sizeA)]

    y_off = rng.integers(0, sizeB)
    z_off = rng.integers(0, sizeB)
    while y_off == z_off:
        z_off = rng.integers(0, sizeB)

    y_idx = flat[offB + y_off]
    z_idx = flat[offB + z_off]

    return x_idx, y_idx, z_idx


@njit
def _get_cosine(X, x_idx, y_idx, z_idx, undefined=0.0):
    d = X.shape[1]
    scale1 = 0.0
    scale2 = 0.0
    for j in range(d):
        scale1 = max(scale1, abs(X[y_idx, j] - X[x_idx, j]))
        scale2 = max(scale2, abs(X[z_idx, j] - X[x_idx, j]))

    if scale1 == 0.0 or scale2 == 0.0:
        return undefined

    # Normalize differences before squaring, preserving small separations at
    # large offsets. Only overflowing differences need coordinate scaling first.
    overflow1 = not np.isfinite(scale1)
    overflow2 = not np.isfinite(scale2)
    if overflow1:
        scale1 = 0.0
        for j in range(d):
            scale1 = max(scale1, abs(X[y_idx, j]), abs(X[x_idx, j]))
    if overflow2:
        scale2 = 0.0
        for j in range(d):
            scale2 = max(scale2, abs(X[z_idx, j]), abs(X[x_idx, j]))

    dot = 0.0
    norm1 = 0.0
    norm2 = 0.0
    for j in range(d):
        v1 = (
            X[y_idx, j] / scale1 - X[x_idx, j] / scale1
            if overflow1
            else (X[y_idx, j] - X[x_idx, j]) / scale1
        )
        v2 = (
            X[z_idx, j] / scale2 - X[x_idx, j] / scale2
            if overflow2
            else (X[z_idx, j] - X[x_idx, j]) / scale2
        )

        dot += v1 * v2
        norm1 += v1 * v1
        norm2 += v2 * v2

    res = (dot / np.sqrt(norm1)) / np.sqrt(norm2)
    return min(1.0, max(-1.0, res))


def _rays(points, anchors, endpoints):
    """Return unit rays and the mask on which angle zero is prescribed."""
    a, b = points[endpoints], points[anchors, None]
    with np.errstate(over="ignore"):
        v = a - b
    bad = ~np.isfinite(v).all(axis=2)
    if bad.any():
        i, j = np.nonzero(bad)
        v[i, j] = a[j] / 2 - b[i, 0] / 2
    scale = np.max(np.abs(v), axis=2, keepdims=True)
    zero = scale == 0
    np.divide(v, scale, out=v, where=~zero)
    np.divide(v, np.linalg.norm(v, axis=2, keepdims=True), out=v, where=~zero)
    return v, zero[..., 0]


def _energy(u, v):
    gram = u.swapaxes(1, 2) @ v
    return np.einsum("ijk,ijk->i", gram, gram)


def _direct(u, v, zero_x, zero_y):
    """Evaluate row blocks of the cosine matrices for one anchor."""
    total = 0.0
    m = len(u)
    for start in range(0, m, max(1, 262144 // m)):
        stop = min(start + max(1, 262144 // m), m)
        a = u[start:stop] @ u.T
        b = v[start:stop] @ v.T
        a[zero_x[start:stop], :] = a[:, zero_x] = 1.0
        b[zero_y[start:stop], :] = b[:, zero_y] = 1.0
        diff = np.clip(a, -1, 1) - np.clip(b, -1, 1)
        np.fill_diagonal(diff[:, start:], 0.0)
        total += np.sum(diff * diff)
    return total / 8


def _losses(x, y, anchors, endpoints):
    m = len(endpoints)
    d = max(x.shape[1], y.shape[1])
    batch = max(1, min(64, 524288 // (m * d)))
    for start in range(0, len(anchors), batch):
        rows = anchors[start : start + batch]
        u, a = _rays(x, rows, endpoints)
        v, b = _rays(y, rows, endpoints)
        if d >= m:
            direct = np.ones(len(rows), dtype=bool)
            losses = np.empty(len(rows))
        else:
            # ||UU' - VV'||²_F, with two orders per pair and a unit factor 1/4.
            losses = (_energy(u, u) + _energy(v, v) - 2 * _energy(u, v)) / 8
            # Re-evaluate near cancellation and any undefined angles directly.
            direct = (a | b).any(axis=1) | (losses <= 1e-12 * m * m)
        for r in np.flatnonzero(direct):
            losses[r] = _direct(u[r], v[r], a[r], b[r])
        yield from losses


def exact(x, y, blocks):
    """Sum every eligible triple without materializing the triple list."""
    ids, sizes, offsets, eligible, mass = blocks
    if np.array_equal(x, y):
        return 0.0
    totals = []
    for b in eligible:
        start = offsets[b]
        stop = start + sizes[b]
        anchors = np.concatenate((ids[:start], ids[stop:]))
        totals.append(fsum(_losses(x, y, anchors, ids[start:stop])))
    return min(1.0, fsum(totals) / int(mass[-1]))
