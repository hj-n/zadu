"""Audit the six-point Pearson theorem and enclose the fixture scores."""

from fractions import Fraction as F
from itertools import combinations
from math import inf, isqrt, nextafter

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric

SPEC = read("metrics/pearson_r.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])


def inputs():
    return [
        dict(
            id=c["id"],
            original=DATA[c["dataset"]]["original"],
            projection=DATA[c["dataset"]]["projection"],
            gap=c.get("gap"),
        )
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "PR").glob("*.lean"),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/pearson_r.json",
        ]
    )


def geometry(points):
    ds = [
        [sum((v - w) ** 2 for v, w in zip(x, y, strict=True)) for y in points]
        for x in points
    ]
    nearest = []
    for i, row in enumerate(ds):
        low = min(row[:i] + row[i + 1 :])
        nearest.append([j for j, v in enumerate(row) if i != j and v == low])
    return dict(
        squared=[ds[i][j] for i, j in combinations(range(len(points)), 2)],
        nearest=nearest,
    )


def sqrt_bounds(x):
    """Use a fine grid for nearly equal lengths at magnitude 2**52."""
    scale = 10**90
    a = isqrt(x.numerator * scale**2 // x.denominator)
    lo = F(a, scale)
    return lo, lo if lo * lo == x else F(a + 1, scale)


def enclosure(x, y):
    """Bound centered products from squared lengths using rational endpoints."""
    n = len(x)

    def totals(squares):
        lo, hi = map(sum, zip(*(sqrt_bounds(F(t)) for t in squares), strict=True))
        ss = sum(squares)
        return lo, hi, ss - hi**2 / n, ss - lo**2 / n

    a, b, u, v = totals(x)
    c, d, w, z = totals(y)
    if min(u, w) <= 0:
        raise ValueError("Both distance vectors need positive variance")
    products = [sqrt_bounds(F(i * j)) for i, j in zip(x, y, strict=True)]
    left, right = map(sum, zip(*products, strict=True))
    num = left - b * d / n, right - a * c / n
    den = sqrt_bounds(u * w)[0], sqrt_bounds(v * z)[1]
    ratios = [p / q for p in num for q in den]
    return min(ratios), max(ratios)


def score_error(value, interval, tol):
    actual = F.from_float(float(value))
    error = max(abs(actual - bound) for bound in interval)
    if error > F(str(tol)):
        raise AssertionError(f"Pearson discrepancy exceeds tolerance for {value}")
    rounded = float(error)
    return nextafter(rounded, inf) if F(rounded) < error else rounded


def exact_targets(answers):
    targets = {}
    for c, case, a in zip(inputs(), CASES, answers, strict=True):
        x, y = (geometry(c[k]) for k in ("original", "projection"))
        if (a["id"], a["original"], a["projection"]) != (c["id"], x, y):
            raise ValueError(f"Exact geometry disagreement for {c['id']}")
        interval = enclosure(x["squared"], y["squared"])
        if not 0 <= interval[1] - interval[0] < F(1, 10**35):
            raise ValueError("Wide Pearson enclosure")
        gap = c["gap"]
        if gap is not None:
            t = 9 * (gap - 2) ** 2
            r = F(t, t + 80)
            if gap <= 5 or interval != (r, r):
                raise ValueError("Pearson formula disagreement")
            for g, ids in zip((x, y), a["maps"], strict=True):
                if g["nearest"] != [[j] for j in ids]:
                    raise ValueError("Unexpected nearest neighbor")
            if any(i == j for i, j in zip(*a["maps"], strict=True)):
                raise ValueError("Some nearest neighbors were preserved")
        elif a["maps"] is not None:
            raise ValueError("Unexpected witness maps")
        score_error(
            case["expected"]["pearson_r"],
            interval,
            SPEC["comparison"]["absolute_tolerance"],
        )
        targets[c["id"]] = interval
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "pr", "PR.Correlation", SPEC, CASES, source_hash, inputs, exact_targets
    )
