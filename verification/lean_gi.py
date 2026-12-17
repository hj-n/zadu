"""Audit the Gap Index geometry, rational scores and two denominator rules."""

from fractions import Fraction as F

from .checks import DATA, ROOT, check_design, check_regions, read
from .lean_common import (
    PROJECT,
    implementation_error,
    recorded_cases,
    source_digest,
    verify_rank_metric,
)
from .reference.gap import empty_circles, reference

SPEC = read("metrics/gap_index.json")
EVIDENCE = ROOT / SPEC["formal_specification"]["evidence"]
TOL = SPEC["comparison"]["absolute_tolerance"]
CASES = [
    c for c in read(SPEC["fixtures"]) if "kite" in c or c["dataset"] == "thin_share"
]
PUBLIC = [c for c in CASES if "profile" not in c]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "GI").glob("*.lean"),
            ROOT / "gi_witness.py",
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/gap_index.json",
        ]
    )


def inputs():
    return [dict(id=c["id"], **DATA[c["dataset"]]) for c in PUBLIC]


def exact_targets(answers):
    by_dataset = {}
    for c, a in zip(PUBLIC, answers, strict=True):
        data = DATA[c["dataset"]]
        x, y = data["original"], data["projection"]
        faces = empty_circles(y)
        if not faces or len(faces) != 2 or c["params"]:
            raise ValueError(
                "Expected two strict Delaunay faces and default parameters"
            )
        paper, rows = reference(x, y, faces)
        released, _ = reference(x, y, faces, denominator_floor=F(1, 10**6))
        p, q, _ = zip(*rows.values(), strict=True)
        tv = sum(abs(u - v) for u, v in zip(p, q, strict=True)) / 2
        bound = 2 * (1 - min(q)) / (2 - min(q))
        expected = dict(
            id=c["id"],
            faces=list(map(list, faces)),
            p=list(map(str, p)),
            q=list(map(str, q)),
            tv=str(tv),
            bound=str(bound),
            paper=str(paper),
            released=str(released),
        )
        if (
            a != expected
            or paper != 2 * tv / (1 + tv)
            or not 0 <= released <= paper <= bound < 1
            or ("reciprocal" in c.get("kite", {}) and released != bound)
        ):
            raise ValueError(f"Exact GI disagreement for {c['id']}")
        by_dataset[c["dataset"]] = (paper, released)
    targets = {}
    for c in CASES:
        paper, released = by_dataset[c["dataset"]]
        if c not in PUBLIC and c["params"] != {"denominator_floor": 0.0}:
            raise ValueError("Expected the paper denominator")
        targets[c["id"]] = ({"gap_index": released if c in PUBLIC else paper}, {})
        implementation_error(c["expected"], {}, targets[c["id"]], TOL)
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


def compare_geometry(answers):
    targets = exact_targets(answers)
    for case in CASES:
        if case in PUBLIC:
            check_regions(case, TOL)
        else:
            check_design("gi", case, TOL, exact=targets[case["id"]])
    return targets


if __name__ == "__main__":
    verify_rank_metric(
        "gi", "GI.Flip", SPEC, PUBLIC, source_hash, inputs, compare_geometry
    )
