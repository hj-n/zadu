"""Recompute scores from a walk's row IDs and partition labels using fractions."""

from fractions import Fraction as F
from itertools import combinations
from statistics import mean

from .neighbors import orders


def similarity(points, k, design):
    weights = [
        {j: k + int(not design) - r for r, j in enumerate(row[:k])}
        for row in orders(points)
    ]
    values = {
        (i, j): sum(w * other.get(t, 0) for t, w in own.items()) if i != j else 0
        for i, own in enumerate(weights)
        for j, other in enumerate(weights)
    }
    peak = max(values.values())
    return {pair: F(v, peak) if peak else F(0) for pair, v in values.items()}


def replay(x, y, events, k, alpha=0.1, profile="theoretical", *, include_local=False):
    if profile not in {"legacy", "theoretical", "paper"}:
        raise ValueError(profile)
    design = profile != "legacy"
    a, b = (similarity(z, k, design) for z in (x, y))

    def distance(s):
        return 1 / (s + F(str(alpha)))

    def between(s, left, right):
        return distance(mean(s[i, j] for i in left for j in right))

    scores, vertices = {}, {}
    for name, u, v in (("steadiness", a, b), ("cohesiveness", b, a)):
        scale = (
            distance(0) - distance(1)
            if profile == "theoretical"
            else max(distance(u[t]) - distance(v[t]) for t in u)
        )
        numerator = F(0)
        weight = 0
        logs = [{} for _ in x]
        for direction, ids, labels in events:
            if name != direction:
                continue
            groups = {}
            for i, label in zip(ids, labels, strict=True):
                key = label if label >= 0 else ("noise", i)
                groups.setdefault(key, []).append(i)
            for left, right in combinations(groups.values(), 2):
                size = len(left) * len(right)
                delta = between(u, left, right) - between(v, left, right)
                if design or delta > 0:
                    weight += size
                if design and not scale and delta > 0:
                    raise ValueError("Positive loss with zero observed range")
                if not design and delta <= 0:
                    continue
                contribution = size * max(0, delta) / scale if scale else F(0)
                numerator += contribution
                for i in left:
                    for j in right:
                        logs[i].setdefault(j, []).append(contribution)
                        logs[j].setdefault(i, []).append(contribution)
        if design and not weight:
            raise ValueError("A direction needs at least one pair")
        scores[name] = float(1 - numerator / weight) if weight else 1.0
        vertices[name] = [
            sum(mean(series) for series in row.values()) if row or not design else None
            for row in logs
        ]
    if design and not include_local:
        return scores, {}
    local = {}
    for name, other in (("steadiness", "cohesiveness"), ("cohesiveness", "steadiness")):
        values = vertices[name]
        peak = max((v for v in values if v is not None), default=0) or 1
        factor = 1.0 if design else max(1.0, 2 * (1 - scores[other]))
        local["local_" + name] = [
            1 - float(v / peak) * factor if v is not None else float("nan")
            for v in values
        ]
    return scores, local
