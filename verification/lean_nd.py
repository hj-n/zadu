"""Audit the ND bounds, replication and zero condition and compare exact squared scores with the released paths."""

from decimal import Decimal, localcontext
from fractions import Fraction as F

from .checks import DATA, ROOT, read
from .lean_common import (
    PROJECT,
    positions,
    recorded_cases,
    source_digest,
    verify_rank_metric,
)

SPEC = read("metrics/neighbor_dissimilarity.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
RELEASED = [c for c in CASES if c.get("profile") != "reference_only"]


def inputs():
    return [
        dict(
            id=c["id"],
            k=c["params"]["k"],
            graph_mode=c["params"].get("graph_mode", "undirected"),
            **{key: DATA[c["dataset"]][key] for key in ("original", "projection")},
        )
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "ND").glob("*.lean"),
            PROJECT / "LCMC/Score.lean",
            *(
                PROJECT / "TNC" / name
                for name in ("Rank.lean", "Score.lean", "Order.lean", "Ties.lean")
            ),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/neighbor_dissimilarity.json",
        ]
    )


def graph(points, k, mode):
    ranks = positions(points)
    if mode not in {"directed", "undirected"}:
        raise ValueError("Unknown ND graph mode")
    return [
        {
            j
            for j, r in enumerate(row)
            if 0 < r <= k or (mode == "undirected" and 0 < ranks[j][i] <= k)
        }
        for i, row in enumerate(ranks)
    ]


def exact_case(case):
    k, mode = case["k"], case["graph_mode"]
    a, b = [graph(case[key], k, mode) for key in ("original", "projection")]
    changed = [x != y for x, y in zip(a, b, strict=True)]
    # Traverse unordered pairs once. Each contributes twice in the full matrix.
    delta = [
        len(a[i] & a[j]) - len(b[i] & b[j]) for i in range(len(a)) for j in range(i)
    ]
    total = max(sum(max(0, sign * d) ** 2 for d in delta) for sign in (-1, 1))
    return changed, not any(delta), F(2 * total, k * k)


def upper_squared(n, k, mode):
    if k == 1:
        return F((n - 1) * (n - 2))
    cap = min(k, n - 2) if mode == "directed" else n - 2
    return n * (n - 1) * F(cap - max(0, 2 * k - n), k) ** 2


def exact_targets(answers):
    targets = {}
    for case, answer in zip(inputs(), answers, strict=True):
        if any(case[key] != answer[key] for key in ("id", "graph_mode")):
            raise ValueError("ND fixture or graph mode changed")
        squared = F(answer["squared"])
        limit = upper_squared(len(case["original"]), case["k"], case["graph_mode"])
        if F(answer["upper_squared"]) != limit or not 0 <= squared <= limit:
            raise ValueError(f"Incorrect ND bound for {case['id']}")
        same = answer["equal_counts"]
        if (answer["changed"], same, squared) != exact_case(case) or same != (
            squared == 0
        ):
            raise ValueError(f"Exact reference disagreement for {case['id']}")
        targets[case["id"]] = squared
    return targets


def score_error(value, squared, tol):
    """Compare with sqrt(squared) by squaring rational interval endpoints."""
    actual, eps = F.from_float(float(value)), F(str(tol))
    if actual < 0 or (actual == 0) != (squared == 0):
        raise AssertionError("ND zero condition or sign violated")
    if not max(0, actual - eps) ** 2 <= squared <= (actual + eps) ** 2:
        raise AssertionError("ND differs from the exact square root")
    # Decimal rounding affects only the reported error, never the checks above.
    with localcontext() as ctx:
        ctx.prec = 60
        target = (Decimal(squared.numerator) / squared.denominator).sqrt()
        return float(abs(Decimal.from_float(float(value)) - target))


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "nd", "ND.Proofs", SPEC, RELEASED, source_hash, inputs, exact_targets
    )
