# Local Continuity Meta-Criteria

LCMC measures how much the original and projected neighborhoods overlap after
accounting for the overlap expected by chance.

A positive score means the two spaces share more neighbors than expected
by chance. Negative values mean fewer shared neighbors. Report `k` with
each score because both the baseline and the maximum depend on it.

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

Fix the original set and draw a uniform subset of size k from the other
m = n − 1 rows, without replacement. Each original neighbor has probability
k/m of being selected, giving k²/m shared neighbors in expectation.
Subtracting k/m from the overlap fraction gives an expected score of zero
under this sampling model.

## Score range

For both local and global scores, the exact bounds over rankings are

```text
max(0, 2k − m) / k − k / m  ≤  LCMC  ≤  1 − k / m
```

With only m candidates, the two sets must share at least 2k − m IDs
whenever 2k exceeds m. For example, with four rows and k = 2, the two
sets share at least one of the three candidates. The smallest possible
score is then 1/2 − 2/3 = −1/6. Across all valid n and k the score
never falls below −1/2. At k = m every score is zero.

The global maximum occurs exactly when the two sets agree at every
anchor. Swapping the two spaces or changing the order within each
selected set preserves the score. A tie at the cutoff can change which
rows are selected when the input rows are reordered.

## Verification

Lean proves the chance correction, bounds, maximum and invariances.
The [proofs and exact results](https://github.com/hj-n/zadu/tree/codex/tnc-verification/verification/lean/LCMC)
include a cutoff tie example. The numerical checks compare every
pointwise and global result with an exact fraction.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/lcmc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/local_continuity_meta_criteria.py)

## References

- [Lisha Chen, Andreas Buja (2009). Local Multidimensional Scaling for Nonlinear Dimension Reduction, Graph Drawing, and Proximity Analysis](https://doi.org/10.1198/jasa.2009.0111). Pages 212–213, adjusted overlap in equation (10).
