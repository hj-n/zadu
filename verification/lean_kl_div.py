"""Audit KL proofs and compare exact geometry and density error bounds."""

from fractions import Fraction as F
from functools import lru_cache
from math import ceil, floor, inf, nextafter

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric
from .lean_dtm import SCALE, intervals, score_interval

SPEC = read("metrics/kl_divergence.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
RELEASED = [c for c in CASES if c.get("profile") != "reference_only"]
SCALES = (F(1, 25), F(2, 25), F(2, 5), F(4, 5), F(1))


def inputs():
    return [
        {
            "id": c["id"],
            **{k: DATA[c["dataset"]][k] for k in ("original", "projection")},
        }
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "KL").glob("*.lean"),
            PROJECT / "DTM/TopoAE.lean",
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/kl_divergence.json",
        ]
    )


@lru_cache(maxsize=512)
def log_small(x):
    """Bound log(x) for 1 <= x <= 2 by the positive atanh series."""
    x = F(x)
    if not 1 <= x <= 2:
        raise ValueError("Log series argument out of range")
    z = (x - 1) / (x + 1)
    # Round each power outwards on a fixed rational grid.
    z2 = z * z
    low, high = floor(z * SCALE), ceil(z * SCALE)
    lo = hi = 0
    for j in range(1, 80, 2):
        lo += low // j
        hi += (high + j - 1) // j
        low, high = floor(low * z2), ceil(high * z2)
    # All remaining denominators are at least 81, and z <= 1/3.
    return F(2 * lo, SCALE), F(2 * hi, SCALE) + F(2 * high, 81 * SCALE) / (1 - z2)


def log_bounds(x):
    x = F(x)
    if x <= 0:
        raise ValueError("Log requires a positive argument")
    if x < 1:
        lo, hi = log_bounds(1 / x)
        return -hi, -lo
    n = 0
    while x > 2:
        x /= 2
        n += 1
    a, b = log_small(x)
    c, d = log_small(F(2))
    return a + n * c, b + n * d


def divergence_interval(p, q):
    lo = hi = F(0)
    for (a, b), (c, d) in zip(p, q, strict=True):
        u = log_bounds(a / d)[0]
        v = log_bounds(b / c)[1]
        lo += min(a * u, b * u)
        hi += max(a * v, b * v)
    return max(F(0), lo), hi


def density_intervals(x, y, sigma):
    def profile(rows):
        diam = max(map(max, rows))
        if not diam or sigma <= 0:
            raise ValueError("Positive diameter and bandwidth required")
        return [[-F(v, diam) / sigma for v in row] for row in rows]

    a, b = profile(x), profile(y)
    kl = divergence_interval(intervals(a, "topoae"), intervals(b, "topoae"))
    return kl, score_interval(a, b, "topoae")


def squared(points):
    return [
        [sum((a - b) ** 2 for a, b in zip(i, j, strict=True)) for j in points]
        for i in points
    ]


def scale_intervals(y):
    """Use all 30 ordered pairs, whose integer counts sum to 624."""
    edges = [(i, j) for i in range(6) for j in range(6) if i != j]
    p = [F(100 if i // 2 == j // 2 else 1, 624) for i, j in edges]
    result = []
    for t in SCALES:
        w = [1 / (1 + t * t * y[i][j]) for i, j in edges]
        total = sum(w)
        q = [v / total for v in w]
        result.append(
            (q, divergence_interval(zip(p, p, strict=True), zip(q, q, strict=True)))
        )
    return result


def check_scale(c, answer, y):
    if (answer["x"], answer["y"]) != (c["original"], c["projection"]):
        raise ValueError("Scale coordinates differ from the theorem")
    for mat, (q, _) in zip(answer["q"], scale_intervals(y), strict=True):
        expected = iter(q)
        if mat != [
            [str(next(expected)) if i != j else "0" for j in range(6)] for i in range(6)
        ]:
            raise ValueError("Student probabilities differ from Lean")


def exact_targets(answers):
    targets = {}
    for c, case, answer in zip(inputs(), CASES, answers, strict=True):
        x, y = squared(c["original"]), squared(c["projection"])
        rows = [r[:i] + r[i + 1 :] for i, r in enumerate(x)]
        ties = [r.count(min(r)) for r in rows]
        if (answer["id"], answer["original"], answer["projection"], answer["ties"]) != (
            c["id"],
            x,
            y,
            ties,
        ):
            raise ValueError(f"Exact geometry disagreement for {c['id']}")
        params = case["params"]
        if c["id"] == "kl_scale_tsne":
            check_scale(c, answer["scale"], y)
        if params.get("method", "density") == "density":
            kl, _ = density_intervals(x, y, F(str(params.get("sigma", 0.1))))
            if not 0 <= kl[1] - kl[0] < F(1, 10**35):
                raise ValueError("Invalid KL enclosure")
            score_error(
                case["expected"]["kl_divergence"],
                kl,
                SPEC["comparison"]["absolute_tolerance"],
            )
            targets[c["id"]] = kl
        elif not max(ties) <= params["perplexity"] <= len(x) - 1:
            raise ValueError("Infeasible perplexity")
        else:
            # Only geometry and feasibility are exact here. The numerical
            # score oracle in reference/pairs.py is independent of the fit.
            targets[c["id"]] = None
    return targets


def score_error(value, interval, tol):
    # A floating-point sum can round below zero even when the exact KL is zero.
    actual = F.from_float(float(value))
    error = max(abs(actual - t) for t in interval)
    if error > F(str(tol)):
        raise AssertionError(f"KL discrepancy exceeds tolerance for {value}")
    rounded = float(error)
    return nextafter(rounded, inf) if F(rounded) < error else rounded


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "kl_div", "KL.Scale", SPEC, RELEASED, source_hash, inputs, exact_targets
    )
