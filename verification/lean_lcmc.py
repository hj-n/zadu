"""Check the LCMC theorems and compare exact scores with both NumPy paths."""

from fractions import Fraction as F
from statistics import mean

from .checks import DATA, ROOT, read
from .lean_common import (
    PROJECT,
    positions,
    recorded_cases,
    source_digest,
    verify_rank_metric,
)

SPEC = read("metrics/local_continuity_meta_criteria.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])


def inputs():
    return [
        dict(
            id=c["id"],
            k=c["params"]["k"],
            **{key: DATA[c["dataset"]][key] for key in ("original", "projection")},
        )
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "LCMC").glob("*.lean"),
            *(
                PROJECT / "TNC" / name
                for name in ("Rank.lean", "Score.lean", "Order.lean")
            ),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/local_continuity_meta_criteria.json",
        ]
    )


def exact_case(case):
    k, m = case["k"], len(case["original"]) - 1
    baseline = F(k, m)

    def neighbors(points):
        for row in positions(points):
            yield {j for j, rank in enumerate(row) if 1 <= rank <= k}

    a, b = (neighbors(case[name]) for name in ("original", "projection"))
    rows = [F(len(x & y), k) - baseline for x, y in zip(a, b, strict=True)]
    return mean(rows), rows, F(max(0, 2 * k - m), k) - baseline, 1 - baseline


def exact_targets(answers):
    targets = {}
    for case, answer in zip(inputs(), answers, strict=True):
        if case["id"] != answer["id"]:
            raise ValueError("LCMC fixture order changed")
        score, rows = F(answer["score"]), list(map(F, answer["rows"]))
        if (score, rows, F(answer["lower"]), F(answer["upper"])) != exact_case(case):
            raise ValueError(f"Exact reference disagreement for {case['id']}")
        targets[case["id"]] = {"lcmc": score}, {"local_lcmc": rows}
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "lcmc", "LCMC.Chance", SPEC, CASES, source_hash, inputs, exact_targets
    )
