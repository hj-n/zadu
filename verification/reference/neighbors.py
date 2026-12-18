"""Small Euclidean examples. Every list contains row IDs, nearest first."""

from fractions import Fraction as F
from itertools import permutations
from math import dist, fsum, log, sqrt
from statistics import mean

import numpy as np


def orders(points):
    return [
        sorted(
            (j for j in range(len(points)) if j != i),
            key=lambda j, row=row: (dist(row, points[j]), j),
        )
        for i, row in enumerate(points)
    ]


def columns(**values):
    return {key: float(mean(col)) for key, col in values.items()}, {
        "local_" + key: list(map(float, col)) for key, col in values.items()
    }


def topographic(x, y, k=20, ties="index"):
    """Combine squared ratios across anchors exactly, then weight by rank."""
    n = len(x)
    k = n - 1 if k is None else k
    if ties != "index" or not 1 <= k < n:
        raise ValueError("Invalid Topographic Product specification")

    def integers(points):
        rows = [[F(float(v)) for v in row] for row in points]
        denominator = max(v.denominator for row in rows for v in row)
        return [[int(v * denominator) for v in row] for row in rows]

    def ordered(points, i):
        d = {
            j: sum((a - b) ** 2 for a, b in zip(points[i], row, strict=True))
            for j, row in enumerate(points)
            if i != j
        }
        return d, sorted(d, key=lambda j: (d[j], j))[:k]

    u, v = integers(x), integers(y)
    products = [F(1)] * k
    for i in range(n):
        dx, a = ordered(u, i)
        dy, b = ordered(v, i)
        for r, (j, other) in enumerate(zip(a, b, strict=True)):
            products[r] *= F(dx[other] * dy[other], dx[j] * dy[j])
    # Each rank r occurs in every prefix of width t >= r. Squared
    # distances contribute a second factor of two to the denominator.
    value = fsum(
        (log(q.numerator) - log(q.denominator)) * fsum(1 / t for t in range(r, k + 1))
        for r, q in enumerate(products, 1)
    )
    return {"topographic_product": value / (4 * n * k)}, {}


def ranks(
    alias,
    x,
    y,
    labels,
    k,
    tie_method="index",
    graph_mode="directed",
    normalization="theoretical",
):
    n = len(x)
    a, b = orders(x), orders(y)
    if alias == "nh":
        return columns(
            neighborhood_hit=[
                F(sum(labels[j] == labels[i] for j in row[:k]), k)
                for i, row in enumerate(b)
            ]
        )
    if alias == "lcmc":
        return columns(
            lcmc=[
                F(len(set(u[:k]) & set(v[:k])), k) - F(k, n - 1)
                for u, v in zip(a, b, strict=True)
            ]
        )
    if alias == "mrre":
        if normalization == "paper":
            scale = sum(F(abs(n + 1 - 2 * r), r) for r in range(1, k + 1))
        elif normalization == "theoretical":
            scale = max(
                sum(
                    F(abs((n - r if r <= m else r - m) - r), r) for r in range(1, k + 1)
                )
                for m in range(k + 1)
            )
        else:
            raise ValueError(normalization)

        def direction(u, v):
            if not scale:
                return F(1)
            return (
                1
                - sum(F(abs(v.index(j) + 1 - r), r) for r, j in enumerate(u[:k], 1))
                / scale
            )

        return columns(
            mrre_false=[direction(b[i], a[i]) for i in range(n)],
            mrre_missing=[direction(a[i], b[i]) for i in range(n)],
        )
    if alias == "ca_tnc":
        if tie_method not in {"index", "expected"}:
            raise ValueError(tie_method)
        if tie_method == "expected" and n > 7:
            raise ValueError("Enumerating priorities is limited to seven rows")
        rows = []
        for i in range(n):

            def loss(priority, i=i):
                u = (
                    sorted(priority, key=a[i].index)
                    if tie_method == "index"
                    else sorted(priority, key=lambda j: dist(x[i], x[j]))
                )
                v = (
                    sorted(priority, key=b[i].index)
                    if tie_method == "index"
                    else sorted(priority, key=lambda j: dist(y[i], y[j]))
                )
                t = sum(
                    u.index(j) + 1 - k
                    for j in set(v[:k]) - set(u[:k])
                    if labels[i] != labels[j]
                )
                c = sum(
                    v.index(j) + 1 - k
                    for j in set(u[:k]) - set(v[:k])
                    if labels[i] == labels[j]
                )
                return t, c

            priorities = [a[i]] if tie_method == "index" else permutations(a[i])
            totals = list(zip(*(loss(p) for p in priorities), strict=True))
            bound = sum(range(1, n - k)[-k:])
            rows.append([1 - F(sum(z), len(z) * bound) for z in totals])
        return columns(
            ca_trustworthiness=[t for t, c in rows], ca_continuity=[c for t, c in rows]
        )
    if alias == "nd":

        def graph(order):
            adj = [set(u[:k]) for u in order]
            if graph_mode == "undirected":
                for i, u in enumerate(order):
                    for j in u[:k]:
                        adj[j].add(i)
            return adj

        g, h = graph(a), graph(b)
        delta = [
            len(g[i] & g[j]) - len(h[i] & h[j])
            for i in range(n)
            for j in range(n)
            if i != j
        ]
        return {
            "neighbor_dissimilarity": sqrt(
                max(sum(max(0, s * d) ** 2 for d in delta) for s in (-1, 1))
            )
            / k
        }, {}
    raise KeyError(alias)


def procrustes(x, y, k, tie_method="index"):
    """Minimum squared residual via the nuclear norm for input dimension >= output."""

    if tie_method != "index":
        raise ValueError("Expected index ties")

    def centered(points, idx):
        z = np.array([points[j] for j in idx[:k]], dtype=float)
        return z - z.mean(axis=0)

    terms = []
    for a in orders(x):
        u, v = centered(x, a), centered(y, a)
        energy = np.sum(u * u)
        if not energy:
            raise ValueError("Zero neighborhood variance")
        cross = sum(np.linalg.svd(u.T @ v, compute_uv=False))
        terms.append(float((energy + np.sum(v * v) - 2 * cross) / energy))
    return {"procrustes": mean(terms)}, {}
