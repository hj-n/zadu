"""Check the sharp class-size bound against exhaustive CADI on a line."""

from fractions import Fraction as F
from math import comb

from .checks import DATA, ROOT, check_design, read
from .lean_common import (
    PROJECT,
    implementation_error,
    recorded_cases,
    source_digest,
    verify_rank_metric,
)

KEY = "class_angular_distortion_index"
SPEC = read(f"metrics/{KEY}.json")
EVIDENCE = ROOT / SPEC["formal_specification"]["evidence"]
TOL = SPEC["comparison"]["absolute_tolerance"]
CASES = [c for c in read(SPEC["fixtures"]) if "line" in c]
PUBLIC = [c for c in CASES if "profile" not in c]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "CADI").glob("*.lean"),
            ROOT / "cadi_witness.py",
            ROOT / SPEC["fixtures"],
            ROOT / f"metrics/{KEY}.json",
        ]
    )


def inputs():
    return [
        dict(
            id=c["id"],
            original=[x for (x,) in DATA[c["dataset"]]["original"]],
            projection=[y for (y,) in DATA[c["dataset"]]["projection"]],
        )
        for c in CASES
    ]


def exact_targets(answers):
    targets = {}
    for c, a in zip(CASES, answers, strict=True):
        m = c["line"]["m"]
        pairs = comb(m, 2)
        loss = m**2 // 4 if c["line"]["split"] else 0
        mean = F(loss, pairs)
        expected = dict(id=c["id"], pairs=pairs, loss=str(loss), mean=str(mean))
        if (
            a != expected
            or DATA[c["dataset"]]["labels"] != [0] + [1] * m
            or (m == 2) != (c in PUBLIC)
            or c["params"] != ({"random_seed": 17} if m == 2 else {"exact": True})
        ):
            raise ValueError(f"Exact CADI disagreement for {c['id']}")
        targets[c["id"]] = ({KEY: mean}, {})
        implementation_error(c["expected"], {}, targets[c["id"]], TOL)
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


def compare_population(answers):
    targets = exact_targets(answers)
    for case in CASES:
        if case not in PUBLIC:
            check_design("cadi", case, TOL, exact=targets[case["id"]])
    return targets


if __name__ == "__main__":
    verify_rank_metric(
        "cadi", "CADI.Sharp", SPEC, PUBLIC, source_hash, inputs, compare_population
    )
