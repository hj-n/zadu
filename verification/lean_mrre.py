"""Verify the MRRE theorems, exact references and the released NumPy paths."""

import argparse
import json
import subprocess
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
from statistics import mean

from .checks import DATA, ROOT, check, read
from .lean_common import FOUNDATIONS, PROJECT, audit_dependencies, lake, source_digest

SPEC = read("metrics/mean_relative_rank_error.json")
FORMAL = SPEC["formal_specification"]
EVIDENCE = ROOT / FORMAL["evidence"]
CASES = read(SPEC["fixtures"])
KEYS = ("mrre_false", "mrre_missing")


def inputs():
    cases = [dict(id=c["id"], k=c["params"]["k"], **DATA[c["dataset"]]) for c in CASES]
    cases.append(
        dict(id="only_neighbor", k=1, original=[[0], [1]], projection=[[1], [1]])
    )
    return [
        {key: c[key] for key in ("id", "k", "original", "projection")}
        | {"normalization": mode}
        for c in cases
        for mode in ("paper", "theoretical")
    ]


def source_hash():
    return source_digest(
        [
            *(PROJECT / "MRRE").glob("*.lean"),
            *(
                PROJECT / "TNC" / name
                for name in ("Rank.lean", "Score.lean", "Order.lean")
            ),
            ROOT / "mrre_witness.py",
            ROOT / SPEC["fixtures"],
            ROOT / "fixtures/datasets.json",
            ROOT / "metrics/mean_relative_rank_error.json",
        ]
    )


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


def exhaustive_max(n, k):
    if not 1 <= k < n <= 8:
        raise ValueError("Enumerate only small valid rank assignments")
    return max(
        sum(F(abs(s - r), r) for r, s in enumerate(order, 1))
        for order in permutations(range(1, n), k)
    )


def exact_case(case):
    a, b = (positions(case[name]) for name in ("original", "projection"))
    n, k = len(a), case["k"]
    if case["normalization"] == "paper":
        scale = sum(F(abs(n + 1 - 2 * r), r) for r in range(1, k + 1))
    elif case["id"] == "paper_30":
        # The maximal_cut theorem identifies m=12. Check its cost directly.
        scale = sum(
            F(abs(s - r), r)
            for r, s in enumerate([*range(29, 17, -1), *range(1, 9)], 1)
        )
    else:
        scale = exhaustive_max(n, k)

    def column(base, other):
        for x, y in zip(base, other, strict=True):
            loss = sum(
                F(abs(r - s), r) for r, s in zip(x, y, strict=True) if 1 <= r <= k
            )
            yield 1 - loss / scale if scale else F(1)

    rows = [list(column(b, a)), list(column(a, b))]
    return scale, list(map(mean, rows)), rows


def exact_targets(answers):
    targets = {}
    for case, answer in zip(inputs(), answers, strict=True):
        if any(case[key] != answer[key] for key in ("id", "normalization")):
            raise ValueError("MRRE case or normalization changed")
        scores = list(map(F, answer["scores"]))
        rows = [list(map(F, col)) for col in answer["rows"]]
        if (F(answer["divisor"]), scores, rows) != exact_case(case):
            raise ValueError(f"Exact reference disagreement for {case['id']}")
        if case["normalization"] == "paper":
            targets[case["id"]] = dict(zip(KEYS, scores, strict=True)), {
                "local_" + name: values for name, values in zip(KEYS, rows, strict=True)
            }
    return targets


def recorded_targets():
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    if evidence["source_sha256"] != source_hash():
        raise ValueError(
            "Stale MRRE evidence. Run python -m verification.lean_mrre --record"
        )
    names = {name for group in FORMAL["theorems"].values() for name in group}
    deps = evidence["dependencies"]
    if (
        evidence["theorems"] != FORMAL["theorems"]
        or set(deps) != names
        or any(not set(items) <= FOUNDATIONS for items in deps.values())
    ):
        raise ValueError("Unexpected MRRE proof dependencies")
    return exact_targets(evidence["cases"])


def implementation_error(scores, rows, targets, tol):
    errors = []
    for observed, exact in zip((scores, rows), targets, strict=True):
        if observed.keys() != exact.keys():
            raise AssertionError("Unexpected MRRE outputs")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", action="store_true", help="Save the checked exact MRRE results"
    )
    args = parser.parse_args()
    import zadu

    if Path(zadu.__file__).resolve().parent != ROOT.parent / "src/zadu":
        parser.error("Install this checkout in editable mode")
    before = source_hash()
    subprocess.run(["lake", "build", "MRRE.Witness"], cwd=PROJECT, check=True)
    deps = audit_dependencies(lake("env", "lean", "MRRE/Audit.lean"), FORMAL)
    answers = json.loads(
        lake("env", "lean", "--run", "MRRE/Check.lean", stdin=json.dumps(inputs()))
    )
    targets = exact_targets(answers)
    results = [
        check(
            "mrre",
            case,
            path,
            SPEC["comparison"]["absolute_tolerance"],
            exact=targets[case["id"]],
        )
        for case in CASES
        for path in SPEC["profiles"]["released"]["paths"]
    ]
    if before != source_hash():
        raise RuntimeError("MRRE sources changed during verification")
    evidence = {
        "metric_id": SPEC["metric_id"],
        "toolchain": (PROJECT / "lean-toolchain").read_text().strip(),
        "source_sha256": before,
        "theorems": FORMAL["theorems"],
        "dependencies": deps,
        "cases": answers,
    }
    if args.record:
        EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    elif evidence != json.loads(EVIDENCE.read_text(encoding="utf-8")):
        raise ValueError("Run differs from recorded MRRE results")
    print(f"Verified {len(FORMAL['theorems'])} properties, {len(deps)} declarations")
    print(f"{len(answers)} exact comparisons and {len(results)} API checks passed")
    print(f"Max absolute error: {max(c['max_abs_error'] for c in results):.3g}")


if __name__ == "__main__":
    main()
