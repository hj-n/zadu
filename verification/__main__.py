"""Run independent checks from an editable source checkout."""

import argparse
import json
from pathlib import Path

import zadu
from zadu.registry import METRIC_LOOKUP, METRICS

from .checks import ROOT
from .report import record, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--metric", choices=sorted(METRIC_LOOKUP))
    selection.add_argument("--all", action="store_true")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Refresh the complete report after a successful --all run",
    )
    args = parser.parse_args()
    if args.record and not args.all:
        parser.error("--record requires --all")
    if Path(zadu.__file__).resolve().parent != ROOT.parent / "src/zadu":
        parser.error("Install this checkout in editable mode")
    metrics = METRICS if args.all else (METRIC_LOOKUP[args.metric],)
    reports = {metric.alias: verify(metric) for metric in metrics}
    output = json.dumps(reports, indent=2, allow_nan=False)
    if args.record:
        record(reports)
    print(output)


if __name__ == "__main__":
    main()
