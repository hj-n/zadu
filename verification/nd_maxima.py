"""Small exact ND maxima over Euclidean inputs of unrestricted dimension."""

from fractions import Fraction
from itertools import combinations, product

import numpy as np


def edge_order(rows):
    """Order unordered pairs by increasing distance, or reject a one-way cycle."""
    n = len(rows)
    pending = set(range(n))
    level = {}
    while pending:
        sinks = {
            i for i in pending if all(j not in pending or i in rows[j] for j in rows[i])
        }
        if not sinks:
            return None
        for i in sorted(sinks):
            level[i] = len(level)
        pending -= sinks

    def priority(edge):
        i, j = edge
        if j in rows[i] and i in rows[j]:
            return -1
        if j in rows[i]:
            return level[i]
        if i in rows[j]:
            return level[j]
        return n

    return sorted(combinations(range(n), 2), key=priority)


def coordinates(n, order):
    """Realize the ordered distances using equal-norm integer vectors."""
    points = [[] for _ in range(n)]
    for weight, pair in enumerate(reversed(order), 1):
        for i, point in enumerate(points):
            # Both endpoints share the first axis. Other rows have private axes.
            block = [0] * (n + 1)
            block[0 if i in pair else i + 1] = weight
            point.extend(block)
    return points


def maximum(n, k, mode):
    """Return the largest squared score and two realizing coordinate arrays."""
    if not 1 <= k < n <= 5 or mode not in {"directed", "undirected"}:
        raise ValueError(
            "This exhaustive check covers 1 <= k < n <= 5 and both ND modes"
        )
    choices = [combinations([j for j in range(n) if i != j], k) for i in range(n)]
    representatives = {}
    for rows in product(*choices):
        order = edge_order(rows)
        if order is None:
            continue
        graph = list(map(set, rows))
        if mode == "undirected":
            for i, row in enumerate(rows):
                for j in row:
                    graph[j].add(i)
        counts = tuple(len(a & b) for a, b in combinations(graph, 2))
        representatives.setdefault(counts, order)

    # All ordered pairs occur, so the positive part also covers the reverse sign.
    vectors = np.array(list(representatives), dtype=np.int64)
    best, pair = -1, None
    for i, row in enumerate(vectors):
        differences = np.maximum(row - vectors, 0)
        totals = (differences * differences).sum(axis=1)
        j = int(totals.argmax())
        if totals[j] > best:
            best, pair = int(totals[j]), (i, j)
    x, y = (coordinates(n, representatives[tuple(vectors[i])]) for i in pair)
    return Fraction(2 * best, k * k), x, y


if __name__ == "__main__":
    print("n k directed_squared undirected_squared")
    for n in range(2, 6):
        for k in range(1, n):
            print(
                n, k, *(maximum(n, k, mode)[0] for mode in ("directed", "undirected"))
            )
