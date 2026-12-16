"""Check the T&C guide with independent, small-integer Euclidean examples."""

import json
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SPEC = json.loads(
    (ROOT / "metrics/trustworthiness_continuity.json").read_text(encoding="utf-8")
)
CASES = json.loads((ROOT / SPEC["fixtures"]).read_text(encoding="utf-8"))


def reference(original, projection, k, ties="index"):
    """Return pairs of exact row scores. Exhaustive tie averaging is for tiny inputs."""
    n = len(original)
    if n != len(projection) or not 1 <= k <= n - 2:
        raise ValueError("Require aligned rows and 1 <= k <= n-2")
    if ties not in {"index", "expected"}:
        raise ValueError("Unknown tie rule")
    if ties == "expected" and n > 7:
        raise ValueError("Exhaustive tie averaging is limited to seven rows")

    # Sum the largest possible penalties for one anchor directly.
    replacements = min(k, n - 1 - k)
    maximum = sum(rank - k for rank in range(n - replacements, n))

    def squared(a, b):
        return sum((u - v) ** 2 for u, v in zip(a, b, strict=True))

    def penalty(base, target):
        return sum(base.index(j) + 1 - k for j in target[:k] if j not in base[:k])

    rows = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        dx = {j: squared(original[i], original[j]) for j in others}
        dy = {j: squared(projection[i], projection[j]) for j in others}
        orders = permutations(others) if ties == "expected" else [others]
        t = c = count = 0
        for order in orders:
            # Stable sorting preserves the same priority in both neighborhoods.
            x = sorted(order, key=dx.__getitem__)
            y = sorted(order, key=dy.__getitem__)
            t += penalty(x, y)
            c += penalty(y, x)
            count += 1
        rows.append(
            (1 - Fraction(t, count * maximum), 1 - Fraction(c, count * maximum))
        )
    return rows


def expected(case):
    ties = SPEC["profiles"][case["profile"]]["ties"]
    rows = reference(case["original"], case["projection"], case["k"], ties)
    columns = list(zip(*rows, strict=True))
    return tuple(map(mean, columns)), columns


def compare(case, path, *, targets=None):
    """Compare every global and per-row value against the independent calculation."""
    import numpy as np

    from zadu import ZADU, ExecutionConfig
    from zadu.registry import METRICS

    if case["profile"] != "released":
        raise ValueError("Only released cases can be run against the public API")
    metric = next(item for item in METRICS if item.id == SPEC["metric_id"])
    config = SPEC["comparison"]
    original = np.array(case["original"], dtype=config["dtype"])
    projection = np.array(case["projection"], dtype=config["dtype"])
    k = case["k"]
    if path == "direct":
        scores, local = metric.load().measure(
            original, projection, k=k, return_local=True
        )
    elif path == "runner":
        runner = ZADU(
            [{"id": metric.alias, "params": {"k": k}}],
            original,
            return_local=True,
            execution=ExecutionConfig(backend=config["backend"], dtype=config["dtype"]),
        )
        (scores,), (local,) = runner.measure(projection)
    else:
        raise ValueError(f"Unknown execution path {path!r}")

    if targets is None:
        from .lean_tnc import recorded_targets

        targets = recorded_targets()[case["id"]]
    target, columns = targets
    outputs = SPEC["outputs"]
    if set(scores) != set(outputs) or set(local) != set(outputs.values()):
        raise AssertionError("Unexpected T&C output keys")
    errors = []
    for key, value, column in zip(
        ("trustworthiness", "continuity"), target, columns, strict=True
    ):
        local_key = outputs[key]
        for observed, exact in [(scores[key], value), (local[local_key], column)]:
            actual = np.asarray(observed)
            wanted = np.asarray(exact, dtype=object)
            if actual.shape != wanted.shape or not np.isfinite(actual).all():
                raise AssertionError(f"Invalid value or shape for {key}")
            # Preserve the returned binary64 value and the exact rational target.
            for y, r in zip(actual.flat, wanted.flat, strict=True):
                error = abs(Fraction.from_float(float(y)) - r)
                limit = Fraction(str(config["absolute_tolerance"])) + Fraction(
                    str(config["relative_tolerance"])
                ) * abs(r)
                if error > limit:
                    raise AssertionError(
                        f"{case['id']} / {path} / {key}: {error} > {limit}"
                    )
                errors.append(float(error))
    return {
        "case": case["id"],
        "path": path,
        "expected": case["expected"],
        "scores": scores,
        "max_abs_error": max(errors),
    }


def run():
    import platform
    import subprocess

    import numpy as np

    import zadu

    if Path(zadu.__file__).resolve().parent != ROOT.parent / "src/zadu":
        raise RuntimeError(
            "Install this checkout in editable mode before recording results"
        )
    from .lean_tnc import recorded_targets

    targets = recorded_targets()
    checks = []
    for case in CASES:
        if case["profile"] == "released":
            for path in SPEC["profiles"]["released"]["paths"]:
                checks.append(compare(case, path, targets=targets[case["id"]]))
    return {
        "metric_id": SPEC["metric_id"],
        "zadu": zadu.__version__,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "review": SPEC["review"],
        "comparison": SPEC["comparison"],
        "reference_only": [c["id"] for c in CASES if c["profile"] == "reference_only"],
        "comparisons": checks,
        "max_abs_error": max(check["max_abs_error"] for check in checks),
    }


def summary(report):
    """Produce the MkDocs snippet from one recorded run."""
    checks = report["comparisons"]
    n = len({item["case"] for item in checks})
    tol = report["comparison"]["absolute_tolerance"]
    return (
        "| Source review | Formal proof | Numerical comparisons |\n"
        "| --- | --- | --- |\n"
        f"| {report['review']['source']} | `{report['review']['formal_proof']}` | "
        f"{len(checks)} passed across {n} inputs |\n\n"
        f"ZADU {report['zadu']} · Python {report['python']} · NumPy {report['numpy']}\n\n"
        f"Maximum absolute error **{report['max_abs_error']:.3g}** "
        f"with absolute tolerance **{tol:g}**.\n"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", action="store_true", help="Refresh the result and MkDocs snippet"
    )
    args = parser.parse_args()
    report = run()
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.record:
        from zadu.registry import METRICS

        from .report import STATUS, status_page

        directory = ROOT / "results"
        # Preserve the original single-measure recording command.
        reports = {
            m.alias: (
                report
                if m.alias == "tnc"
                else json.loads(
                    (directory / f"{m.alias}.json").read_text(encoding="utf-8")
                )
            )
            for m in METRICS
        }
        page = status_page(reports)
        directory.mkdir(exist_ok=True)
        (directory / "tnc.json").write_text(output + "\n", encoding="utf-8")
        (directory / "tnc.md").write_text(summary(report), encoding="utf-8")
        STATUS.write_text(page, encoding="utf-8")
    print(output)
