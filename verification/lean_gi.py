"""Audit the Gap Index geometry, rational scores and two denominator rules."""

from fractions import Fraction as F

from .checks import DATA, ROOT, check_regions, read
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
    return [dict(id=c["id"], **DATA[c["dataset"]]) for c in CASES]


def exact_targets(answers):
    targets = {}
    for c, a in zip(CASES, answers, strict=True):
        data = DATA[c["dataset"]]
        x, y = data["original"], data["projection"]
        faces = empty_circles(y)
        if (
            not faces
            or len(faces) != 2
            or c["params"] not in ({}, {"denominator_floor": 1e-6})
        ):
            raise ValueError("Expected two strict Delaunay faces and a supported floor")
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
        value = released if c["params"].get("denominator_floor") else paper
        targets[c["id"]] = ({"gap_index": value}, {})
        implementation_error(c["expected"], {}, targets[c["id"]], TOL)
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


def compare_geometry(answers):
    targets = exact_targets(answers)
    for case in CASES:
        check_regions(case, TOL)
    return targets


if __name__ == "__main__":
    verify_rank_metric(
        "gi", "GI.Flip", SPEC, CASES, source_hash, inputs, compare_geometry
    )
