"""Recheck the T&C proofs and compare Lean's rational scores with ZADU."""

import argparse
import hashlib
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

from .tnc import CASES, ROOT, SPEC, compare, expected

PROJECT = ROOT / "lean"
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
FOUNDATIONS = {"propext", "Classical.choice", "Quot.sound"}


def source_hash():
    digest = hashlib.sha256()
    files = [
        PROJECT / name
        for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json")
    ]
    files += [*PROJECT.glob("*.lean"), *PROJECT.glob("TNC/*.lean")]
    files += [ROOT / SPEC["fixtures"], ROOT / "metrics" / (SPEC["metric_id"] + ".json")]
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def audit(log):
    """Check transitive dependencies reported by Lean for every named result."""
    found = {}
    for line in log.splitlines():
        match = re.fullmatch(r"'([^']+)' depends on axioms: \[(.*)\]", line)
        if match:
            name, deps = match.groups()
            axioms = set(deps.split(", "))
            if not axioms <= FOUNDATIONS:
                raise ValueError(
                    f"{name} uses unexpected axioms: {axioms - FOUNDATIONS}"
                )
            found[name] = sorted(axioms)
        elif line.endswith(" does not depend on any axioms"):
            found[line.split("'")[1]] = []
        elif line.strip():
            raise ValueError(f"Unexpected Lean output: {line}")
    names = {name for group in FORMAL["theorems"].values() for name in group}
    if not names or set(found) != names:
        raise ValueError(f"Check the theorem inventory: {names ^ set(found)}")
    return found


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


def lake(*args, stdin=None):
    return subprocess.run(
        ["lake", *args],
        cwd=PROJECT,
        input=stdin,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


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
