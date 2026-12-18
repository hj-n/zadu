"""Audit NH and compare the exact scores with both NumPy entry points."""

from collections import Counter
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

SPEC = read("metrics/neighborhood_hit.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])


def inputs():
    return [
        dict(
            id=c["id"],
            k=c["params"]["k"],
            projection=DATA[c["dataset"]]["projection"],
            labels=DATA[c["dataset"]]["labels"],
        )
        for c in CASES
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "NH").glob("*.lean"),
            PROJECT / "LCMC/Score.lean",
            *(
                PROJECT / "TNC" / name
                for name in ("Rank.lean", "Score.lean", "Order.lean")
            ),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/neighborhood_hit.json",
        ]
    )


def exact_case(case):
    labels, k = case["labels"], case["k"]
    n = len(labels)
    ranks = positions(case["projection"])
    edges = [
        (i, j) for i, row in enumerate(ranks) for j, r in enumerate(row) if 1 <= r <= k
    ]
    counts = Counter(i for i, j in edges if labels[i] == labels[j])
    rows = [F(counts[i], k) for i in range(n)]
    sizes = Counter(labels)
    baseline = F(sum(s * (s - 1) for s in sizes.values()), n * (n - 1))
    shuffled = None
    if n <= 6:
        shuffled = mean(
            F(sum(p[i] == p[j] for i, j in edges), n * k) for p in permutations(labels)
        )
        if shuffled != baseline:
            raise ValueError("Permutation average differs from class counts")
    return mean(rows), rows, baseline, shuffled


def exact_targets(answers):
    targets = {}
    for case, answer in zip(inputs(), answers, strict=True):
        if case["id"] != answer["id"]:
            raise ValueError("NH fixture order changed")
        score, rows = F(answer["score"]), list(map(F, answer["rows"]))
        baseline = F(answer["baseline"])
        shuffled = None if answer["shuffled"] is None else F(answer["shuffled"])
        if (score, rows, baseline, shuffled) != exact_case(case) or F(
            answer["full"]
        ) != baseline:
            raise ValueError(f"Exact reference disagreement for {case['id']}")
        targets[case["id"]] = {"neighborhood_hit": score}, {
            "local_neighborhood_hit": rows
        }
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "nh", "NH.Chance", SPEC, CASES, source_hash, inputs, exact_targets
    )
