"""Pinned Lean projects, transitive axiom checks and evidence digests."""

import hashlib
import re
import subprocess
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
