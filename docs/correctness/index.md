# Verification status

This page records checks for individual measures. Source review tracks the
equations used to define a score. A formal proof would establish a stated
mathematical property under explicit assumptions. Numerical comparisons test
a specific implementation on concrete inputs.

## Trustworthiness and Continuity

--8<-- "verification/results/tnc.md"

The [worked example and references](../measures/trustworthiness-continuity.md)
explain both rank penalties. The recorded run used the
[0.5.4 implementation](https://github.com/hj-n/zadu/tree/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu)
with Euclidean distances and float64 inputs.

Each input exercises the direct function and the NumPy runner separately.
Each comparison checks both global scores and every entry of both pointwise
arrays. The independent calculation orders integer squared distances and
uses exact fractions for the penalties and means. The tolerance allows for
floating-point rounding when the library scales and averages the penalties.

The inputs cover a change of nearest neighbor, reversing the spaces,
preserved neighborhoods, two neighbors, a tie at the cutoff and coincident
rows. The results apply to these small examples. Accelerator backends,
geodesic distances, supplied ranks and large datasets are outside this run.

### Reproduce the checks

From the repository root in an environment with Python 3.10 or later, run

```bash
python -m pip install -e .
python -m verification.tnc
```

The command prints JSON with the revision, environment, exact target scores,
observations and largest absolute error for each path. The source checkout
also contains `verification/results/tnc.json` and the
`verification/README.md` guide. Only comparisons against the public API
count toward the table. The separate reference-only examples exercise the
mathematical definition in isolation.
