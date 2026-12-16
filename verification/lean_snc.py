"""Audit the two reference normalizers separately from the released API."""

import argparse
import json
import subprocess
from fractions import Fraction as F
from pathlib import Path
from statistics import mean

from .checks import DATA, ROOT, check, check_design, read
from .lean_common import (
    PROJECT,
    audit_dependencies,
    implementation_error,
    lake,
    recorded_cases,
    source_digest,
)
from .reference.snc import similarity

SPEC = read("metrics/steadiness_cohesiveness.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
TOL = SPEC["comparison"]["absolute_tolerance"]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "SNC").glob("*.lean"),
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/steadiness_cohesiveness.json",
        ]
    )


def direction(x, y):
    """Independently sort neighbors and use fractions for the fixed groups."""
    a, b = (similarity(points, 3, design=True) for points in (x, y))

    def distance(s):
        return 1 / (F(1, 10) + s)

    observed = max(distance(a[p]) - distance(b[p]) for p in a)
    bound = distance(0) - distance(1)
    left, right = ([s[0, 1], s[0, 2]] for s in (a, b))
    loss = max(F(0), distance(mean(left)) - distance(mean(right)))
    return {
        "original": [v for (v,) in x],
        "projection": [v for (v,) in y],
        "cross": [[str(u), str(v)] for u, v in zip(left, right, strict=True)],
        "observed": str(observed),
        "bound": str(bound),
        "loss": str(loss),
        "paper": str(1 - loss / observed),
        "theoretical": str(1 - loss / bound),
    }


def exact_targets(answers):
    raw = DATA["snc_five"]
    x, y = raw["original"], raw["projection"]
    if answers != [direction(x, y), direction(y, x)]:
        raise ValueError("Exact SNC witness disagreement")
    targets = {}
    by_id = {c["id"]: c for c in CASES}
    names = ("steadiness", "cohesiveness")
    for i, key in enumerate(("snc_five", "snc_five_swapped")):
        data = DATA[key]
        for mode in ("theoretical", "paper"):
            case = by_id[f"{key}_{mode}"]
            if (
                case["dataset"] != key
                or case["profile"] != "reference_only"
                or case["params"] != dict(k=3, alpha=0.1, profile=mode)
                or case["events"] != [[name, [0, 1, 2], [0, 1, 1]] for name in names]
                or direction(data["original"], data["projection"]) != answers[i]
            ):
                raise ValueError("Unexpected SNC witness inputs")
            scores = {
                "steadiness": F(answers[i][mode]),
                "cohesiveness": F(answers[1 - i][mode]),
            }
            implementation_error(case["expected"], {}, (scores, {}), TOL)
            targets[case["id"]] = (scores, {})
    return targets


def recorded_targets():
    return exact_targets(recorded_cases(SPEC, source_hash()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Refresh proof evidence")
    args = parser.parse_args()
    import zadu

    if Path(zadu.__file__).resolve().parent != ROOT.parent / "src/zadu":
        parser.error("Install this checkout in editable mode")
    digest = source_hash()
    subprocess.run(["lake", "build", "SNC.Witness"], cwd=PROJECT, check=True)
    deps = audit_dependencies(lake("env", "lean", "SNC/Audit.lean"), FORMAL)
    answers = json.loads(lake("env", "lean", "--run", "SNC/Check.lean"))
    targets = exact_targets(answers)
    released = []
    for case in CASES:
        if case.get("profile") == "reference_only":
            check_design("snc", case, TOL, exact=targets.get(case["id"]))
        else:
            for path in SPEC["profiles"]["released"]["paths"]:
                released.append(check("snc", case, path, TOL))
    if digest != source_hash():
        raise RuntimeError("Proof sources changed during verification")
    evidence = {
        "metric_id": SPEC["metric_id"],
        "toolchain": (PROJECT / "lean-toolchain").read_text().strip(),
        "source_sha256": digest,
        "theorems": FORMAL["theorems"],
        "dependencies": deps,
        "cases": answers,
    }
    if args.record:
        EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    elif evidence != json.loads(EVIDENCE.read_text(encoding="utf-8")):
        raise ValueError("Run differs from recorded results")
    print(f"Verified {len(FORMAL['theorems'])} properties, {len(deps)} declarations")
    print(f"{len(targets)} fixed-partition comparisons against Lean passed")
    print(f"{len(released)} separate released API checks against walk replay passed")


if __name__ == "__main__":
    main()
