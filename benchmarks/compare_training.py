"""Pair fixed training runs, preserving missing or numerically divergent cells."""

import argparse
import csv
import json
from pathlib import Path
from statistics import geometric_mean

import numpy as np

if __package__:
    from .benchmark_training import PRIMARY, PROFILES, REAL
else:
    from benchmark_training import PRIMARY, PROFILES, REAL


TARGETS = {"cpu": 30.0, "gpu": 10.0}
BASELINE = "e4957d31ab9d2bf9e399471c0a6e9df7fc5e71e5"


def validate_goal(goal, before, after):
    """Keep the optimization target separate from general diagnostic ratios."""
    if goal == "cpu" and (before, after) != ("cpu4-f64", "cpu4-f64"):
        raise ValueError("CPU goal requires two cpu4-f64 runs")
    if goal == "gpu" and (
        not before.startswith("cpu4-")
        or PROFILES[after][0] == "cpu"
        or PROFILES[before][2] != PROFILES[after][2]
    ):
        raise ValueError("GPU goal requires a matching four-thread CPU reference")


def compare_cell(before, after, name, case, *, rtol, atol, goal=None):
    row = dict(dataset=name, case=case)
    records = []
    arrays = []
    for root in (before, after):
        path = root / name / f"{case}.json"
        if not path.exists():
            return dict(row, status="missing")
        record = json.loads(path.read_text())
        if record["status"] != "ok":
            return dict(row, status="error")
        if (
            record["input"]["name"] != name
            or record["case"] != case
            or record["profile"] != root.name
        ):
            raise ValueError(f"Result identity mismatch for {path}")
        if not path.with_suffix(".npz").exists():
            return dict(row, status="missing")
        records.append(record)
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            arrays.append((data["gradient"], data["final"]))
    a, b = records
    if goal:
        for record in records:
            env = record["env"]
            if env["dirty_src"] is not False or not env["commit"]:
                raise ValueError(
                    "Goal comparisons require clean, recorded source revisions"
                )
        if goal == "cpu" and a["env"]["commit"] != BASELINE:
            raise ValueError("Incorrect CPU baseline revision")
        if goal == "gpu" and a["env"]["commit"] != b["env"]["commit"]:
            raise ValueError("Compare the same revision on CPU and GPU")
        for key in (
            "python",
            "platform",
            "processor",
            "numpy",
            "torch",
            "scipy",
            "sklearn",
            "numba",
        ):
            if a["env"][key] != b["env"][key]:
                raise ValueError(f"Environment differs for {key}")
    for field in (
        "input",
        "metric",
        "params",
        "options",
        "resolved",
        "input_dtype",
        "steps",
        "repeats",
        "lr",
    ):
        if a[field] != b[field]:
            raise ValueError(f"Mismatched {field} for {name}/{case}")
    ga, ya = arrays[0]
    gb, yb = arrays[1]
    expected = (a["input"]["shape"][0], 2)
    if any(v.shape != expected or not np.isfinite(v).all() for v in (ga, gb, ya, yb)):
        raise ValueError(f"Invalid coordinate or gradient array for {name}/{case}")
    if not all(np.isfinite(v) and v > 0 for v in (a["pair_ms"], b["pair_ms"])):
        raise ValueError(f"Invalid duration for {name}/{case}")
    loss_error = abs(b["loss"] - a["loss"])
    grad_error = float(np.linalg.norm(gb - ga))
    norm = float(np.linalg.norm(ga))
    ok = loss_error <= atol + rtol * abs(a["loss"]) and grad_error <= atol + rtol * norm
    return dict(
        row,
        status="ok" if ok else "drift",
        before_ms=a["pair_ms"],
        after_ms=b["pair_ms"],
        speedup=a["pair_ms"] / b["pair_ms"],
        loss_abs=loss_error,
        grad_l2=grad_error,
        grad_ref_l2=norm,
        grad_max=float(np.abs(gb - ga).max()),
        final_rms=float(np.mean((yb - ya) ** 2) ** 0.5),
    )


def summary(rows, goal=None):
    ratios = [r["speedup"] for r in rows if "speedup" in r]
    passed = sum(r["status"] == "ok" for r in rows)
    validated = geometric_mean(ratios) if ratios and passed == len(rows) else None
    target = TARGETS.get(goal)
    return dict(
        target=target,
        target_met=(validated >= target) if target and validated is not None else None,
        faster=sum(v > 1 for v in ratios),
        requested=len(rows),
        measured=len(ratios),
        passed=passed,
        observed_geomean=geometric_mean(ratios) if ratios else None,
        validated_geomean=validated,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--goal", choices=TARGETS)
    args = parser.parse_args()
    validate_goal(args.goal, args.before.name, args.after.name)
    profiles = [PROFILES[p.name] for p in (args.before, args.after)]
    if profiles[0][2] != profiles[1][2]:
        parser.error("Use matching precision for speed comparisons")
    single = profiles[0][2] == "float32"
    rtol = (1e-3 if single else 1e-8) if args.rtol is None else args.rtol
    atol = (1e-6 if single else 1e-11) if args.atol is None else args.atol
    if not (np.isfinite([atol, rtol]).all() and min(atol, rtol) >= 0):
        parser.error("Tolerances must be finite and nonnegative")
    rows = [
        compare_cell(
            args.before, args.after, d, c, rtol=rtol, atol=atol, goal=args.goal
        )
        for d in REAL
        for c in PRIMARY
    ]
    with args.csv.open("w", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    report = dict(summary(rows, args.goal), atol=atol, rtol=rtol)
    print(json.dumps(report, indent=2))
    if report["validated_geomean"] is None or report["target_met"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
