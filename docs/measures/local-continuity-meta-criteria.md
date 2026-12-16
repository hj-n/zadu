# Local Continuity Meta-Criteria

LCMC measures how much the original and projected neighborhoods overlap after
accounting for the overlap expected by chance.

Read `lcmc` relative to zero. A positive value means more shared neighbors than the random baseline. At a fixed `k` the best value is `1 - k / (n - 1)`. When `k = n - 1` every row sees every other row, so the score is always zero.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "lcmc", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Use an integer `1 <= k < n`. The default is `k=20`. Each row excludes itself. Equal distances are ordered by row index.

Set `return_local=True` on the runner for `local_lcmc`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

Let Xᵢ and Yᵢ contain the *k* nearest row IDs to anchor *i* before and after
projection. The local score is |Xᵢ ∩ Yᵢ| / k − k / (n − 1). The global score is
the mean over anchors.

Each original neighbor has probability k / (n − 1) of appearing in an
independently drawn uniform set of size k. Subtracting that fraction makes the
baseline depend on neighborhood size. Report the chosen size with each score.

## Verification

Set intersections and rational arithmetic give an independent baseline for every
row, including tied locations and the full-neighborhood limit.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/lcmc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/local_continuity_meta_criteria.py)

## References

- [Lisha Chen, Andreas Buja (2009). Local Multidimensional Scaling for Nonlinear Dimension Reduction, Graph Drawing, and Proximity Analysis](https://doi.org/10.1198/jasa.2009.0111). Pages 212–213, adjusted overlap in equation (10).
