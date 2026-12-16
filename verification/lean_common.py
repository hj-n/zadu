"""Pinned Lean projects, transitive axiom checks and evidence digests."""

import argparse
import hashlib
import json
import re
import subprocess
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "lean"
FOUNDATIONS = {"propext", "Classical.choice", "Quot.sound"}


def source_digest(files):
    digest = hashlib.sha256()
    files = [
        *files,
        *(
            PROJECT / name
            for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json")
        ),
    ]
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def audit_dependencies(log, formal):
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
    names = {name for group in formal["theorems"].values() for name in group}
    if not names or set(found) != names:
        raise ValueError(f"Check the theorem inventory: {names ^ set(found)}")
    return found


def lake(*args, stdin=None):
    return subprocess.run(
        ["lake", *args],
        cwd=PROJECT,
        input=stdin,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def positions(points):
    """Integer squared distances and ID priority. The anchor stays at rank 0."""
    ranks = []
    for i, point in enumerate(points):
        distances = [
            sum((u - v) ** 2 for u, v in zip(point, other, strict=True))
            for other in points
        ]
        order = sorted(
            (j for j in range(len(points)) if j != i), key=lambda j: (distances[j], j)
        )
        row = [0] * len(points)
        for rank, j in enumerate(order, 1):
            row[j] = rank
        ranks.append(row)
    return ranks


def recorded_cases(spec, digest):
    formal = spec["formal_specification"]
    path = ROOT / formal["evidence"]
    evidence = json.loads(path.read_text(encoding="utf-8"))
    if evidence["source_sha256"] != digest:
        raise ValueError(
            f"Stale evidence for {spec['metric_id']}. Rebuild with --record"
        )
    names = {name for group in formal["theorems"].values() for name in group}
    deps = evidence["dependencies"]
    if (
        evidence["theorems"] != formal["theorems"]
        or set(deps) != names
        or any(not set(items) <= FOUNDATIONS for items in deps.values())
    ):
        raise ValueError("Unexpected proof dependencies")
    return evidence["cases"]


def implementation_error(scores, rows, targets, tol):
    errors = []
    for observed, exact in zip((scores, rows), targets, strict=True):
        if observed.keys() != exact.keys():
            raise AssertionError("Unexpected score keys")
        for key, values in exact.items():
            actual = observed[key]
            if isinstance(values, F):
                actual, values = [actual], [values]
            for y, r in zip(actual, values, strict=True):
                error = abs(F.from_float(float(y)) - r)
                if error > F(str(tol)):
                    raise AssertionError(f"{key} differs from Lean by {error}")
                errors.append(error)
    return float(max(errors))


def verify_rank_metric(alias, target, spec, cases, source_hash, inputs, exact_targets):
    """Build and audit the proofs before comparing either released API."""
    from .checks import check

    formal = spec["formal_specification"]
    path = ROOT / formal["evidence"]
    library = target.split(".")[0]
    parser = argparse.ArgumentParser(
        description=f"Verify {library} and both NumPy paths."
    )
    parser.add_argument(
        "--record", action="store_true", help="Save the checked exact results"
    )
    args = parser.parse_args()
    import zadu

    if Path(zadu.__file__).resolve().parent != ROOT.parent / "src/zadu":
        parser.error("Install this checkout in editable mode")
    before = source_hash()
    subprocess.run(["lake", "build", target], cwd=PROJECT, check=True)
    deps = audit_dependencies(lake("env", "lean", f"{library}/Audit.lean"), formal)
    answers = json.loads(
        lake(
            "env", "lean", "--run", f"{library}/Check.lean", stdin=json.dumps(inputs())
        )
    )
    targets = exact_targets(answers)
    results = [
        check(
            alias,
            case,
            entry,
            spec["comparison"]["absolute_tolerance"],
            exact=targets[case["id"]],
        )
        for case in cases
        for entry in spec["profiles"]["released"]["paths"]
    ]
    if before != source_hash():
        raise RuntimeError("Proof sources changed during verification")
    evidence = {
        "metric_id": spec["metric_id"],
        "toolchain": (PROJECT / "lean-toolchain").read_text().strip(),
        "source_sha256": before,
        "theorems": formal["theorems"],
        "dependencies": deps,
        "cases": answers,
    }
    if args.record:
        path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    elif evidence != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("Run differs from recorded results")
    count = len(formal["theorems"])
    kind = "property" if count == 1 else "properties"
    print(f"Verified {count} {kind}, {len(deps)} declarations")
    print(f"{len(answers)} exact comparisons and {len(results)} API checks passed")
    print(f"Max absolute error: {max(c['max_abs_error'] for c in results):.3g}")
