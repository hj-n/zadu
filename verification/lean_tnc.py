"""Recheck the T&C proofs and compare Lean's rational scores with ZADU."""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from .lean_common import FOUNDATIONS, PROJECT, audit_dependencies, lake, source_digest
from .tnc import CASES, ROOT, SPEC, compare, expected

FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]


def source_hash():
    files = [*PROJECT.glob("*.lean"), *PROJECT.glob("TNC/*.lean")]
    files += [ROOT / SPEC["fixtures"], ROOT / "metrics" / (SPEC["metric_id"] + ".json")]
    return source_digest(files)


def audit(log):
    return audit_dependencies(log, FORMAL)


def exact_targets(answers):
    """Require agreement with both fixed targets and independent Python fractions."""
    if [a["id"] for a in answers] != [c["id"] for c in CASES]:
        raise ValueError("Unexpected T&C fixture IDs or order")
    targets = {}
    for case, answer in zip(CASES, answers, strict=True):
        scores = tuple(map(Fraction, answer["scores"]))
        rows = [tuple(map(Fraction, column)) for column in answer["rows"]]
        if scores != tuple(map(Fraction, case["expected"])) or (
            scores,
            rows,
        ) != expected(case):
            raise ValueError(f"Exact reference disagreement for {case['id']}")
        targets[case["id"]] = scores, rows
    return targets


def recorded_targets():
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    if evidence["source_sha256"] != source_hash():
        raise ValueError(
            "Stale Lean evidence. Run python -m verification.lean_tnc --record"
        )
    if evidence["theorems"] != FORMAL["theorems"]:
        raise ValueError("Unexpected theorem inventory")
    names = {name for group in FORMAL["theorems"].values() for name in group}
    deps = evidence["dependencies"]
    if set(deps) != names or any(
        not set(items) <= FOUNDATIONS for items in deps.values()
    ):
        raise ValueError("Unexpected recorded axiom dependencies")
    return exact_targets(evidence["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", action="store_true", help="Refresh the reviewed T&C evidence"
    )
    args = parser.parse_args()
    import zadu

    if Path(zadu.__file__).resolve().parent != ROOT.parent / "src/zadu":
        parser.error("Install this checkout in editable mode")
    before = source_hash()
    subprocess.run(["lake", "build"], cwd=PROJECT, check=True)
    axioms = audit(lake("env", "lean", "Audit.lean"))
    inputs = [
        {
            "id": case["id"],
            "original": case["original"],
            "projection": case["projection"],
            "k": case["k"],
            "ties": SPEC["profiles"][case["profile"]]["ties"],
        }
        for case in CASES
    ]
    answers = json.loads(
        lake("env", "lean", "--run", "Check.lean", stdin=json.dumps(inputs))
    )
    targets = exact_targets(answers)
    comparisons = [
        compare(case, path, targets=targets[case["id"]])
        for case in CASES
        if case["profile"] == "released"
        for path in SPEC["profiles"]["released"]["paths"]
    ]
    if before != source_hash():
        raise RuntimeError("The Lean sources or fixtures changed during verification")
    evidence = {
        "metric_id": SPEC["metric_id"],
        "toolchain": (PROJECT / "lean-toolchain").read_text().strip(),
        "source_sha256": before,
        "theorems": FORMAL["theorems"],
        "dependencies": axioms,
        "cases": answers,
    }
    if args.record:
        EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    elif evidence != json.loads(EVIDENCE.read_text(encoding="utf-8")):
        raise ValueError("The current run differs from the checked-in evidence")
    print(f"Verified {len(FORMAL['theorems'])} properties, {len(axioms)} declarations")
    print(f"Exact global and pointwise matches for {len(targets)} cases")
    print(
        f"{len(comparisons)} API checks passed, max absolute error "
        f"{max(c['max_abs_error'] for c in comparisons):.3g}"
    )


if __name__ == "__main__":
    main()
