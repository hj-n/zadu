"""Explicit pair lists, exhaustive isotonic fits and sample mass comparisons."""

from decimal import Decimal, localcontext
from itertools import combinations
from math import dist, exp, fsum, hypot, log, sqrt
from statistics import mean


def midranks(values):
    return [sum(t < v for t in values) + (values.count(v) + 1) / 2 for v in values]


def corr(x, y):
    a = [t - mean(x) for t in x]
    b = [t - mean(y) for t in y]
    return dot(a, b) / sqrt(dot(a, a) * dot(b, b))


def dot(a, b):
    return fsum(u * v for u, v in zip(a, b, strict=True))


def isotonic_error(x, y, primary):
    """Enumerate contiguous partitions of at most ten ordered tie groups."""
    pairs = sorted(zip(x, y, strict=True))
    groups = []
    for i, (u, v) in enumerate(pairs):
        if primary or not i or u != pairs[i - 1][0]:
            groups.append([])
        groups[-1].append(v)
    if len(groups) > 10:
        raise ValueError("Isotonic enumeration is limited to ten groups")
    best = float("inf")
    for mask in range(1 << (len(groups) - 1)):
        blocks = [groups[0].copy()]
        for i, group in enumerate(groups[1:]):
            if mask & (1 << i):
                blocks.append([])
            blocks[-1].extend(group)
        levels = list(map(mean, blocks))
        if levels == sorted(levels):
            best = min(
                best,
                fsum(
                    (v - m) ** 2
                    for m, block in zip(levels, blocks, strict=True)
                    for v in block
                ),
            )
    return best


def pairs(alias, x, y, ties="secondary"):
    if alias == "pr":
        # Compute the small integer fixtures independently of binary64 pdist.
        def centered(space):
            lengths = [
                sum(
                    (Decimal(float(u)) - Decimal(float(v))) ** 2
                    for u, v in zip(i, j, strict=True)
                ).sqrt()
                for i, j in combinations(space, 2)
            ]
            center = mean(lengths)
            return [d - center for d in lengths]

        with localcontext() as ctx:
            ctx.prec = 96
            a, b = centered(x), centered(y)
            numerator = sum(u * v for u, v in zip(a, b, strict=True))
            norm = (sum(u * u for u in a) * sum(v * v for v in b)).sqrt()
            return {"pearson_r": float(numerator / norm)}, {}
    a, b = ([dist(i, j) for i, j in combinations(space, 2)] for space in (x, y))
    if alias == "srho":
        return {"spearman_rho": corr(midranks(a), midranks(b))}, {}
    if alias == "nm_stress":
        return {
            "non_metric_stress": sqrt(
                isotonic_error(a, b, ties == "primary") / dot(b, b)
            )
        }, {}
    if alias == "stress":
        # Independent library norms avoid squaring extreme distances.
        return {"stress": dist(a, b) / hypot(*a)}, {}
    # Fit the physical scale directly in high precision, even when the
    # scale itself is too large to represent in binary64.
    with localcontext() as ctx:
        ctx.prec = 96
        u, v = ([Decimal.from_float(d) for d in lengths] for lengths in (a, b))
        factor = sum(i * j for i, j in zip(u, v, strict=True)) / sum(j * j for j in v)
        loss = sum((i - factor * j) ** 2 for i, j in zip(u, v, strict=True))
        score = (loss / sum(i * i for i in u)).sqrt()
        return {"scale_normalized_stress": float(score)}, {}


def profile(points, sigma, mass):
    distances = [sorted(dist(i, j) ** 2 for j in points) for i in points]
    diameter = max(map(max, distances))
    if not diameter:
        raise ValueError("Zero diameter")
    if mass is not None:
        count = mass * len(points)
        if not 1 < count < len(points):
            raise ValueError("Invalid mass")
        whole = int(count)
        return [
            sqrt((sum(row[:whole]) + (count - whole) * row[whole]) / (count * diameter))
            for row in distances
        ]
    raw = [fsum(exp(-v / (sigma * diameter)) for v in row) for row in distances]
    return [v / fsum(raw) for v in raw]


def conditional(points, perplexity=None):
    rows = []
    for i, a in enumerate(points):
        squared = [dist(a, b) ** 2 for j, b in enumerate(points) if j != i]

        def distribution(beta, d=squared):
            weights = [exp(-beta * (v - min(d))) for v in d]
            return [w / fsum(weights) for w in weights]

        if perplexity is None:
            rows.append(distribution(1))
        else:
            nearest = min(squared)
            ties = squared.count(nearest)
            if not ties <= perplexity <= len(squared):
                raise ValueError(
                    f"Row {i} requires perplexity in [{ties}, {len(squared)}]"
                )
            if perplexity == ties:
                rows.append([1 / ties if d == nearest else 0 for d in squared])
                continue
            if perplexity == len(squared):
                rows.append(distribution(0))
                continue
            lo, hi = 0.0, 1.0

            def entropy(beta, prob=distribution):
                return -fsum(v * log(v) for v in prob(beta) if v)

            while entropy(hi) > log(perplexity):
                hi *= 2
            for _ in range(70):
                mid = (lo + hi) / 2
                if entropy(mid) > log(perplexity):
                    lo = mid
                else:
                    hi = mid
            rows.append(distribution(hi))
    return {
        (i, j): p
        for i, row in enumerate(rows)
        for j, p in zip([j for j in range(len(rows)) if j != i], row, strict=True)
    }


def student_infimum(p, y):
    """Small fixtures only. Bracket stationary points on a dyadic mesh.

    Use the ordered-pair derivative and compare both limiting distributions.
    This mesh is independent of the library's interval search and is only
    intended for the separated extrema in these particular fixtures.
    """
    from scipy.optimize import brentq

    d = {e: dist(y[e[0]], y[e[1]]) ** 2 for e in p}

    def evaluate(t):
        w = {e: 1 / (1 + t * r) for e, r in d.items()}
        z = fsum(w.values())
        q = {e: v / z for e, v in w.items()}
        return (
            fsum(v * log(v / q[e]) for e, v in p.items() if v),
            fsum((v - q[e]) * (1 - w[e]) for e, v in p.items()),
        )

    candidates = [evaluate(0)[0]]
    zeros = sum(r == 0 for r in d.values())
    if not zeros:
        z = fsum(1 / r for r in d.values())
        candidates.append(fsum(v * log(v * d[e] * z) for e, v in p.items() if v))
    elif all(not v or not d[e] for e, v in p.items()):
        candidates.append(fsum(v * log(v * zeros) for v in p.values() if v))
    for j in range(-40, 40):
        a, b = 2.0**j, 2.0 ** (j + 1)
        if evaluate(a)[1] <= 0 <= evaluate(b)[1]:
            root = brentq(lambda t: evaluate(t)[1], a, b, xtol=1e-16)
            candidates.append(evaluate(root)[0])
    return max(0.0, min(candidates))


def distributions(
    alias, x, y, sigma=0.1, mass=None, method=None, perplexity=30, scale="none"
):
    if alias == "dtm":
        method = method or "topoae"
        if method not in {"topoae", "chazal"} or (method == "chazal") != (
            mass is not None
        ):
            raise ValueError("Specify mass only for the Chazal reference")
    elif method not in {None, "sne", "tsne", "density"}:
        raise ValueError(method)
    if method in {"sne", "tsne"}:
        p = conditional(x, perplexity)
        if method == "sne":
            q = conditional(y)
        else:
            p = {(i, j): (v + p[j, i]) / (2 * len(x)) for (i, j), v in p.items()}
            if scale == "optimal":
                return {"kl_divergence": student_infimum(p, y)}, {}
            weights = {(i, j): 1 / (1 + dist(y[i], y[j]) ** 2) for i, j in p}
            q = {key: v / fsum(weights.values()) for key, v in weights.items()}
        return {
            "kl_divergence": fsum(v * log(v / q[key]) for key, v in p.items() if v)
        }, {}
    a, b = (profile(points, sigma, mass) for points in (x, y))
    if alias == "dtm":
        value = fsum(abs(u - v) for u, v in zip(a, b, strict=True))
        return {"distance_to_measure": value if mass is None else value / len(x)}, {}
    return {
        "kl_divergence": fsum(u * log(u / v) for u, v in zip(a, b, strict=True))
    }, {}
