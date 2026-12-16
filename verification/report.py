"""Generate and validate the cross-measure evidence table."""

import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import zadu
from zadu.registry import METRICS

from . import tnc
from .checks import ROOT, check, check_design, check_regions, read


def specification(metric):
    return read(f"metrics/{metric.id}.json")


def verify(metric):
    if metric.alias == "tnc":
        return tnc.run()
    spec = specification(metric)
    tol = spec["comparison"]["absolute_tolerance"]
    checks = []
    design = []
    for case in read(spec["fixtures"]):
        if case.get("profile", "released") == "reference_only":
            design.append(check_design(metric.alias, case, tol))
            continue
        for path in spec["profiles"]["released"]["paths"]:
            result = check(metric.alias, case, path, tol)
            if metric.alias == "gi" and path == "direct":
                result["regions"] = check_regions(case, tol)
            if set(result["local_keys"]) != set(spec["outputs"]["local_keys"]):
                raise AssertionError(f"Unexpected pointwise keys for {metric.id}")
            checks.append(result)
    return {
        "metric_id": metric.id,
        "zadu": zadu.__version__,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("numpy", "scipy", "scikit-learn", "numba", "hdbscan")
        },
        "review": spec["review"],
        "comparison": spec["comparison"],
        "reference_only": design,
        "comparisons": checks,
        "max_abs_error": max(record["max_abs_error"] for record in checks),
    }


def table(reports):
    lines = [
        "| Measure | Sources | Formal proof | Checks passed | Max absolute error | Tolerance |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for metric in METRICS:
        result = reports[metric.alias]
        guide = Path(specification(metric)["documentation"]).name
        lines.append(
            f"| [`{metric.alias}`](../measures/{guide}) | {result['review']['source']} | "
            f"`{result['review']['formal_proof']}` | {len(result['comparisons'])} | "
            f"{result['max_abs_error']:.3g} | {result['comparison']['absolute_tolerance']:g} |"
        )
    regions = [c["regions"] for c in reports["gi"]["comparisons"] if "regions" in c]
    largest = max(regions, key=lambda x: x["deformation_error"])
    lines += [
        "",
        f"The largest absolute error for a Gap Index regional deformation was "
        f"`{largest['deformation_error']:.3g}` "
        f"(tolerance `{largest['deformation_atol']:g}` for that case).",
    ]
    return "\n".join(lines) + "\n"


STATUS = ROOT.parent / "docs/correctness/index.md"
BEGIN = "<!-- BEGIN verification -->"
END = "<!-- END verification -->"


def status_page(reports):
    current = STATUS.read_text(encoding="utf-8")
    before, body = current.split(BEGIN)
    _, after = body.split(END)
    return before + BEGIN + "\n\n" + table(reports) + "\n" + END + after


def record(reports):
    page = status_page(reports)
    directory = ROOT / "results"
    for alias, result in reports.items():
        (directory / f"{alias}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    (directory / "tnc.md").write_text(tnc.summary(reports["tnc"]), encoding="utf-8")
    STATUS.write_text(page, encoding="utf-8")
