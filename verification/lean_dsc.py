"""Audit binary DSC bounds and the all-class versus pairwise example."""

from fractions import Fraction as F

from .checks import DATA, ROOT, read
from .lean_common import PROJECT, recorded_cases, source_digest, verify_rank_metric
from .lean_l_tnc import pair_scores

SPEC = read("metrics/distance_consistency.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
RELEASED = [c for c in CASES if c.get("profile") != "reference_only"]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "DSC").glob("*.lean"),
            PROJECT / "LTNC/Bounds.lean",
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/distance_consistency.json",
        ]
    )


def inputs():
    cases = []
    for case in CASES:
        d = DATA[case["dataset"]]
        ids = {label: i for i, label in enumerate(sorted(set(d["labels"])))}
        cases.append(
            dict(
                id=case["id"],
                projection=d["projection"],
                labels=[ids[a] for a in d["labels"]],
                classes=len(ids),
                strict=case["params"].get("strict", False),
            )
        )
    return cases


def assignments(points, labels, strict):
    """Use all rows for means, then find the full set of nearest labels."""
    rows = list(zip(points, labels, strict=True))
    centers = []
    for label in sorted(set(labels)):
        group = [p for p, a in rows if a == label]
        centers.append([F(sum(v), len(group)) for v in zip(*group, strict=True)])
    hits = []
    for i, (p, label) in enumerate(rows):
        distances = [
            sum((a - b) ** 2 for a, b in zip(p, center, strict=True))
            for center in centers
        ]
        low = min(distances)
        tied = [a for a, v in enumerate(distances) if v == low]
        if tied[0] == label and (not strict or len(tied) == 1):
            hits.append(i)
    return centers, hits


def exact_targets(answers):
    targets = {}
    for c, case, a in zip(inputs(), CASES, answers, strict=True):
        args = c["projection"], c["labels"], c["strict"]
        centers, hits = assignments(*args)
        score = F(len(hits), len(c["labels"]))
        if (
            c["id"] != a["id"]
            or centers != [list(map(F, v)) for v in a["centers"]]
            or hits != a["hits"]
            or score != F(a["score"])
            or list(pair_scores(*args)) != list(map(F, a["pairs"]))
            or float(score) != case["expected"]["distance_consistency"]
        ):
            raise ValueError(f"Exact DSC disagreement for {c['id']}")
        targets[c["id"]] = ({"distance_consistency": score}, {})
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


if __name__ == "__main__":
    verify_rank_metric(
        "dsc", "DSC.Witness", SPEC, RELEASED, source_hash, inputs, exact_targets
    )
