# Non-Metric Stress

Measure whether larger original dissimilarities tend to correspond to larger
projected distances. A monotone transformation can absorb nonlinear changes in
spacing.

`non_metric_stress` is a rooted residual between 0 and 1, with zero best. A zero score allows unequal distances to become equal. Use [Spearman correlation](spearman-rho.md) to compare the ranks directly.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "nm_stress"}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

Sort by u and fit a nondecreasing function f that minimizes ∑ᵢ (vᵢ − f(uᵢ))².
Equal original dissimilarities receive a common fitted value. A tied group
contributes once per observed pair to the objective.

Return ‖v − f(u)‖₂ / ‖v‖₂. Both spaces must contain a positive distance. Uniformly
resizing the projection changes the fitted values and the denominator by the same
factor.

## Verification

The reference groups ties and enumerates every contiguous partition of up to ten
ordered pairs. It retains the smallest residual among partitions with
nondecreasing block means.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/nm_stress.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/non_metric_stress.py)

## References

- [J. B. Kruskal (1964). Multidimensional Scaling by Optimizing Goodness of Fit to a Nonmetric Hypothesis](https://doi.org/10.1007/BF02289565). Pages 8–9 and p. 22, disparities and ties.
- [J. B. Kruskal (1964). Nonmetric Multidimensional Scaling: A Numerical Method](https://doi.org/10.1007/BF02289694). Section 8, pp. 126–128, treatment of ties.
