"""Small labeled partitions, centroid scores and independent angular calculations."""

from collections import Counter
from itertools import combinations, permutations
from math import comb, dist, exp, fsum, log, tanh
from statistics import mean, pstdev

import numpy as np


def groups(points, labels):
    return {
        c: [p for p, label in zip(points, labels, strict=True) if label == c]
        for c in sorted(set(labels))
    }


def center(points):
    return tuple(map(mean, zip(*points, strict=True)))


def dsc(points, labels, strict=False):
    centers = {c: center(g) for c, g in groups(points, labels).items()}
    passed = 0
    for p, label in zip(points, labels, strict=True):
        distances = {c: dist(p, m) for c, m in centers.items()}
        if strict:
            passed += all(
                distances[label] < d for c, d in distances.items() if c != label
            )
        else:
            passed += min(distances, key=distances.get) == label
    return passed / len(points)


def internal(points, labels, measure="silhouette", p=2, q=1):
    g = groups(points, labels)
    centers = {c: center(v) for c, v in g.items()}
    if measure == "silhouette":
        scores = []
        for point, label in zip(points, labels, strict=True):
            if len(g[label]) == 1:
                scores.append(0.0)
                continue
            a = fsum(dist(point, j) for j in g[label]) / (len(g[label]) - 1)
            b = min(
                mean(dist(point, j) for j in group)
                for c, group in g.items()
                if c != label
            )
            scores.append((b - a) / max(a, b) if a or b else 0.0)
        value = mean(scores)
    elif measure == "calinski_harabasz":
        between = sum(
            len(v) * dist(centers[c], center(points)) ** 2 for c, v in g.items()
        )
        within = sum(dist(row, centers[c]) ** 2 for c, v in g.items() for row in v)
        value = between * (len(points) - len(g)) / (within * (len(g) - 1))
    elif measure == "davies_bouldin":
        radii = {
            c: mean(dist(row, centers[c]) ** q for row in v) ** (1 / q)
            for c, v in g.items()
        }

        def separation(a, b):
            return sum(
                abs(u - v) ** p for u, v in zip(centers[a], centers[b], strict=True)
            ) ** (1 / p)

        value = mean(
            max((radii[a] + radii[b]) / separation(a, b) for b in g if b != a)
            for a in g
        )
    else:
        raise KeyError(measure)
    return {measure: value}, {}


def external(labels, partition, measure, clustering, exclude_noise=False, beta=1):
    """Partitions are supplied analytically. Enumerate fixed-size label assignments for AMI."""
    if exclude_noise:
        labels, partition = zip(
            *[(a, b) for a, b in zip(labels, partition, strict=True) if b != -1],
            strict=True,
        )
    n = len(labels)
    if n > 8:
        raise ValueError("Exhaustive permutation enumeration is limited to eight rows")
    a, b = Counter(labels), Counter(partition)

    def information(order):
        table = Counter(zip(labels, order, strict=True))
        return fsum(v / n * log(n * v / (a[i] * b[j])) for (i, j), v in table.items())

    if measure == "arand":

        def choose(counts):
            return sum(comb(v, 2) for v in counts.values())

        left, right = choose(a), choose(b)
        overlap = choose(Counter(zip(labels, partition, strict=True)))
        chance = left * right / comb(n, 2)
        value = (overlap - chance) / ((left + right) / 2 - chance)
    else:
        hx, hy = (
            -fsum(v / n * log(v / n) for v in counts.values()) for counts in (a, b)
        )
        mi = information(partition)
        if measure == "ami":
            chance = mean(information(order) for order in set(permutations(partition)))
            value = (mi - chance) / ((hx + hy) / 2 - chance)
        elif measure == "vmeasure":
            value = (1 + beta) * mi / (hx + beta * hy)
        elif measure == "nmi":
            value = 2 * mi / (hx + hy)
        else:
            raise KeyError(measure)
    return {clustering + "_" + measure: value}, {}


def separation_score(points, labels, cvm, rng):
    if cvm in {"dsc", "strict"}:
        return dsc(points, labels, cvm == "strict")
    origin = center(points)
    radii = [dist(p, origin) for p in points]
    if cvm == "ch_a":
        scale = len(points) * pstdev(r * r for r in radii)
        ratio = (
            sum(
                len(g) * dist(center(g), origin) ** 2
                for g in groups(points, labels).values()
            )
            / scale
        )
        # Binary form of Jeon et al. (2025), Eqs. (8)-(13). Convert the
        # calibrated coefficient to Eq. (8), then apply 2*sigmoid(z)-1.
        coefficient = 4.432010535838295 / 2
        return tanh(coefficient * exp(ratio) * ratio / 2)
    sd = pstdev(radii)

    def ratio(order):
        between = within = 0.0
        for g in groups(points, order).values():
            m = center(g)
            between += len(g) * exp(dist(m, origin) / sd)
            within += fsum(exp(dist(p, m) / sd) for p in g)
        return (len(points) - 2) * between / within

    observed = ratio(labels)
    shuffled = list(labels)
    null = []
    for _ in range(20):
        rng.shuffle(shuffled)
        null.append(ratio(shuffled))
    return (observed - mean(null)) / (1 + observed)


def label_scores(x, y, labels, seed, cvm="dsc"):
    rng = np.random.RandomState(seed)
    losses = []
    for a, b in combinations(sorted(set(labels)), 2):
        ids = [i for c in (a, b) for i, last in enumerate(labels) if last == c]
        membership = [int(labels[i] == b) for i in ids]
        u, v = (
            separation_score([points[i] for i in ids], membership, cvm, rng)
            for points in (x, y)
        )
        losses.append(u - v)
    return {
        "label_trustworthiness": 1 - mean(max(0, d) for d in losses),
        "label_continuity": 1 - mean(max(0, -d) for d in losses),
    }, {}


def angular(x, y, labels, random_seed=0, n_triplets=0, exact=False):
    """Use the cosine law on edge lengths. For an exact population, visit every eligible triple."""

    def cosine(points, i, j, last):
        a, b, c = (
            dist(points[u], points[v]) for u, v in [(i, j), (i, last), (j, last)]
        )
        if not a * b:
            return 1.0 if exact else 0.0
        return min(1.0, max(-1.0, (a * a + b * b - c * c) / (2 * a * b)))

    def loss(i, j, last):
        return (cosine(x, i, j, last) - cosine(y, i, j, last)) ** 2 / 4

    if exact:
        result = mean(
            loss(i, j, last)
            for i, a in enumerate(labels)
            for j, last in combinations(range(len(labels)), 2)
            if a != labels[j] == labels[last]
        )
    else:
        rng = np.random.default_rng(random_seed)
        pools = list(groups(list(range(len(x))), labels).values())
        eligible = [g for g in pools if len(g) >= 2]

        def choose(pool):
            return pool[rng.integers(len(pool))]

        values = []
        for _ in range(n_triplets or 10 * len(x)):
            other = choose(eligible)
            anchor = choose(choose([g for g in pools if g != other]))
            j, last = choose(other), choose(other)
            while j == last:
                last = choose(other)
            values.append(loss(anchor, j, last))
        result = mean(values)
    return {"class_angular_distortion_index": result}, {}
