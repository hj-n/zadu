# Contributing to ZADU

Bug fixes, documentation improvements, performance work, and new distortion
measures are welcome.

## Propose a metric without writing code

Open the
[metric proposal form](https://github.com/hj-n/zadu/issues/new?template=metric-proposal.yml)
and provide:

- the metric name;
- the paper or another authoritative description; and
- the reference implementation, if one exists.

For example:

```text
Please add the Gap Index.

Paper: https://arxiv.org/abs/2607.28324
Reference implementation: https://codeberg.org/jros/gap-index
```

Maintainers review the definition, license, and integration requirements.
Include any known difference between the paper and its implementation.

Every metric contribution must include evidence of correctness: an independent
slow oracle, results pinned to a reference implementation revision, or
analytical examples. Original authors and compatible upstream licenses must be
credited, and adaptations must be described.

## Development setup

Use Python 3.10 or newer and install the development and documentation
dependencies:

```bash
python -m pip install -e ".[dev,docs]"
```

Before opening a pull request, run:

```bash
python -m pytest test/test_metric_contract.py -q
python -m pytest
ruff check .
black --check src test scalability_eval benchmarks
python -m mkdocs build --strict
```

To reproduce the release coverage check, install the `torch` extra with
`python -m pip install -e ".[dev,torch]"` and run `sh verification/coverage.sh`.
It runs the full suite, then replays selected training tests with Numba
compilation disabled so coverage can trace the kernel bodies. The combined
report must reach 85%.

Coding agents should also follow
[AGENTS.md](https://github.com/hj-n/zadu/blob/master/AGENTS.md), which contains
the repository-specific metric integration checklist. Pull requests should
explain the user-visible change, the verification performed, and any
compatibility, performance, numerical, citation, or licensing implications.
