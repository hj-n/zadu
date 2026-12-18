"""Verify the MRRE theorems, exact references and both NumPy paths."""

from fractions import Fraction as F
from itertools import permutations
from statistics import mean

from .checks import DATA, ROOT, read
from .lean_common import (
    PROJECT,
    positions,
    recorded_cases,
    source_digest,
    verify_rank_metric,
)

SPEC = read("metrics/mean_relative_rank_error.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
KEYS = ("mrre_false", "mrre_missing")


def inputs():
    return [
        dict(
            id=c["layout_id"],
            k=c["params"]["k"],
            normalization=c["params"]["normalization"],
            **DATA[c["dataset"]],
        )
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "MRRE").glob("*.lean"),
            *(
                PROJECT / "TNC" / name
                for name in ("Rank.lean", "Score.lean", "Order.lean")
            ),
            ROOT / "mrre_witness.py",
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/mean_relative_rank_error.json",
        ]
    )


def exhaustive_max(n, k):
    if not 1 <= k < n <= 8:
        raise ValueError("Enumerate only small valid rank assignments")
    return max(
        sum(F(abs(s - r), r) for r, s in enumerate(order, 1))
        for order in permutations(range(1, n), k)
    )


def exact_case(case):
    a, b = (positions(case[name]) for name in ("original", "projection"))
    n, k = len(a), case["k"]
    if case["normalization"] == "paper":
        scale = sum(F(abs(n + 1 - 2 * r), r) for r in range(1, k + 1))
    elif case["id"] == "paper_30":
        # The maximal_cut theorem identifies m=12. Check its cost directly.
        scale = sum(
            F(abs(s - r), r)
            for r, s in enumerate([*range(29, 17, -1), *range(1, 9)], 1)
        )
    else:
        scale = exhaustive_max(n, k)

    def column(base, other):
        for x, y in zip(base, other, strict=True):
            loss = sum(
                F(abs(r - s), r) for r, s in zip(x, y, strict=True) if 1 <= r <= k
            )
            yield 1 - loss / scale if scale else F(1)

    rows = [list(column(b, a)), list(column(a, b))]
    return scale, list(map(mean, rows)), rows


def exact_targets(answers):
    targets = {}
    for fixture, case, answer in zip(CASES, inputs(), answers, strict=True):
        if any(case[key] != answer[key] for key in ("id", "normalization")):
            raise ValueError("MRRE case or normalization changed")
        scores = list(map(F, answer["scores"]))
        rows = [list(map(F, col)) for col in answer["rows"]]
        if (F(answer["divisor"]), scores, rows) != exact_case(case):
            raise ValueError(f"Exact reference disagreement for {case['id']}")
        targets[fixture["id"]] = dict(zip(KEYS, scores, strict=True)), {
            "local_" + name: values for name, values in zip(KEYS, rows, strict=True)
        }
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "mrre", "MRRE.Witness", SPEC, CASES, source_hash, inputs, exact_targets
    )
