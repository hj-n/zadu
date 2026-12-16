# Reproducing the T&C checks

Run these commands from the root of a ZADU source checkout with Python 3.10
or later. The reference calculation uses the standard library. Comparing it
with the two public entry points requires the local ZADU installation.

```bash
python -m pip install -e .
python -m verification.tnc
```

The command prints JSON and exits unsuccessfully if the exact targets or
any library comparisons fail. It leaves the tracked report unchanged.
To run the regression tests, install `.[dev]` and run
`python -m pytest -q verification/test_tnc.py`.

## Reading the evidence

- The [measure guide](../docs/measures/trustworthiness-continuity.md) works
  through a single input. The [specification](metrics/trustworthiness_continuity.json)
  records the source locations, domain, paths and tolerance.
- The [fixtures](fixtures/trustworthiness_continuity.json) store small
  integer coordinates. The two exact global targets are ordered as
  trustworthiness, then continuity. Row indices start at zero and ranks at one.
- The [reference](tnc.py) sorts squared distances without using ZADU's
  neighbor or rank helpers. It sums the largest possible rank excesses to
  obtain the row divisor and computes both directions with rational arithmetic.
- The [recorded run](results/tnc.json) lists the measured error for each
  input and path. The [status table](results/tnc.md) is generated from that run.
  To refresh both files after reviewing a change, run
  `python -m verification.tnc --record` from the revision being evaluated.

## Scope of the two profiles

**Released** fixtures exercise the standalone function and `ZADU` with
`k < n / 2`. Each check covers scalar values, keys, shapes and every
pointwise result. Ties use ascending row index after removing the anchor.

**Reference only** fixtures exercise the 2.0 design independently. These
are mathematical checks, outside the released API counts. They include
`k = n / 2` and `k = n - 2`. At larger neighborhood sizes only
`min(k, n - 1 - k)` neighbors can be replaced. The largest possible
row penalty is the sum of that many largest rank excesses.

For the expected tie rule, enumerate all permutations of the other row
identities for each anchor. Use the same priority in both spaces, select
the neighbors, then average the penalties. This preserves identical
neighborhoods when both spaces contain coincident rows. Enumeration is
restricted to at most seven rows because the number of orders is factorial.

The verification tools live outside the runtime package. The report
describes numerical examples. Formal proof status is tracked separately.
