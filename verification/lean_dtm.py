"""Audit the DTM bounds and compare the two profiles before exp or sqrt."""

from fractions import Fraction as F
from functools import lru_cache
from math import ceil, floor, inf, isqrt, nextafter

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric

SPEC = read("metrics/distance_to_measure.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
RELEASED = [c for c in CASES if c.get("profile") != "reference_only"]
SCALE = 10**45


def inputs():
    result = []
    for c in CASES:
        d = DATA[c["dataset"]]
        params = c["params"]
        method = params.get("method", "topoae")
        p = F(str(params["mass"] if method == "chazal" else params.get("sigma", 0.1)))
        result.append(
            dict(
                id=c["id"],
                original=d["original"],
                projection=d["projection"],
                method=method,
                numerator=p.numerator,
                denominator=p.denominator,
            )
        )
    return result


def source_hash():
    return source_digest(
        [
            *(PROJECT / "DTM").glob("*.lean"),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/distance_to_measure.json",
        ]
    )


@lru_cache(maxsize=512)
def exp_bounds(x):
    """For x <= 0, bracket exp(x) by alternating sums, then square outwards."""
    x = F(x)
    if x > 0:
        raise ValueError("Expected a nonpositive kernel exponent")
    steps = 0
    while x < -1:
        x /= 2
        steps += 1
    term = total = F(1)
    for k in range(1, 41):
        term *= x / k
        total += term
    # Degree 40 overestimates, degree 41 underestimates on [-1,0].
    lo = floor((total + term * x / 41) * SCALE)
    hi = ceil(total * SCALE)
    for _ in range(steps):
        lo = lo * lo // SCALE
        hi = (hi * hi + SCALE - 1) // SCALE
    return F(lo, SCALE), F(hi, SCALE)


def sqrt_bounds(x):
    """Outward rounding via an integer square root."""
    a = isqrt(x.numerator * SCALE**2 // x.denominator)
    lo = F(a, SCALE)
    return lo, lo if lo * lo == x else F(a + 1, SCALE)


def exact_profile(points, method, p):
    rows = [
        [sum((a - b) ** 2 for a, b in zip(i, j, strict=True)) for j in points]
        for i in points
    ]
    diameter = max(map(max, rows))
    if diameter == 0:
        raise ValueError("Zero diameter")
    if method == "topoae":
        if p <= 0:
            raise ValueError("Invalid bandwidth")
        return [[-F(v, diameter) / p for v in r] for r in rows]
    a = len(points) * p
    if not 1 < a < len(points):
        raise ValueError("Invalid mass")
    # Integrate each ordered atom over its overlap with [0,a].
    weights = [max(0, min(1, a - j)) for j in range(len(points))]
    return [
        sum(v * w for v, w in zip(sorted(r), weights, strict=True)) / (a * diameter)
        for r in rows
    ]


def intervals(profile, method):
    if method == "chazal":
        return [sqrt_bounds(x) for x in profile]
    rows = []
    for row in profile:
        terms = [exp_bounds(x) for x in row]
        rows.append(tuple(map(sum, zip(*terms, strict=True))))
    lo, hi = map(sum, zip(*rows, strict=True))
    return [(a / hi, b / lo) for a, b in rows]


def score_interval(x, y, method):
    lo = hi = F(0)
    for (a, b), (c, d) in zip(intervals(x, method), intervals(y, method), strict=True):
        lo += max(0, a - d, c - b)
        hi += max(b - c, d - a)
    divisor = len(x) if method == "chazal" else 1
    return lo / divisor, hi / divisor


def score_error(value, interval, tol):
    """Require the entire interval to lie within the requested tolerance."""
    actual = F.from_float(float(value))
    lo, hi = interval
    error = max(abs(actual - lo), abs(actual - hi))
    if actual < 0 or error > F(str(tol)):
        raise AssertionError(f"DTM discrepancy exceeds tolerance for {value}")
    rounded = float(error)
    return nextafter(rounded, inf) if F(rounded) < error else rounded


def exact_targets(answers):
    targets = {}
    for c, case, answer in zip(inputs(), CASES, answers, strict=True):
        method = c["method"]
        if (answer["id"], answer["method"]) != (c["id"], method):
            raise ValueError("DTM fixture or method changed")
        p = F(c["numerator"], c["denominator"])
        profiles = []
        for key in ("original", "projection"):
            values = answer[key]
            observed = (
                [list(map(F, row)) for row in values]
                if method == "topoae"
                else list(map(F, values))
            )
            if observed != exact_profile(c[key], method, p):
                raise ValueError(f"Exact profile disagreement for {c['id']}")
            profiles.append(observed)
        interval = score_interval(*profiles, method)
        if interval[1] - interval[0] > F(1, 10**35):
            raise ValueError("Wide DTM enclosure")
        score_error(
            case["expected"]["distance_to_measure"],
            interval,
            SPEC["comparison"]["absolute_tolerance"],
        )
        targets[c["id"]] = interval
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "dtm", "DTM.Witness", SPEC, RELEASED, source_hash, inputs, exact_targets
    )
