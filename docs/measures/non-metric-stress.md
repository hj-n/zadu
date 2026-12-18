# Non-Metric Stress

Measure whether larger original dissimilarities tend to correspond to larger
projected distances. A monotone transformation can absorb nonlinear changes in
spacing.

`non_metric_stress` has minimum 0 and maximum √(1 − 2/n) for n observations with a common fit for tied distances. Lower is better. A zero score allows unequal distances to become equal. Use [Spearman correlation](spearman-rho.md) to compare the ranks directly.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU, make_spec

specs = [make_spec("nm_stress"), make_spec("nm_stress", ties="primary")]
scores, primary = ZADU(specs, original).measure(projection)
```

The development version supports both of Kruskal’s tie policies. The first
specification uses the default `ties="secondary"`. Both specifications
return the key `non_metric_stress` and share the original distance order.

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

Choose fitted lengths h to minimize ∑ᵢ (vᵢ − hᵢ)². A strictly shorter
original distance must have a fitted length no greater than the fitted
length for a longer original distance. Both spaces must contain a positive
distance. Return ‖v − h‖₂ / ‖v‖₂.

## How ties affect the score

- `ties="secondary"` assigns one fitted value to all pairs with the same
  original distance. Each pair carries equal weight, so a group of five
  pairs contributes five observations.
- `ties="primary"` leaves fitted lengths within a tied group free to
  differ. This relaxes the constraints, so its score can only stay the
  same or decrease.

For example, take original positions (0, 1, 2) and projected positions
(0, 1, 3). Sorted by original distance and then projected distance, the
two vectors are u = (1, 1, 2) and v = (1, 2, 3).

| Policy | Fitted lengths h | Score |
| --- | --- | --- |
| Secondary | (1.5, 1.5, 3) | 1/√28 ≈ 0.189 |
| Primary | (1, 2, 3) | 0 |

Only exactly equal **computed** original distances count as ties. If
the last original position moves from 2 to 2.0000000000000004, the
two shorter distances are distinct. Both scores then equal zero.
Rounding during distance calculation can affect this ordering.

## Numerical evaluation

The NumPy implementation uses the pool-adjacent-violators algorithm.
Secondary ties start as a single block with the group's pair count as
its weight. Primary ties start as individual observations in increasing
order of projected length within each tie. Whenever adjacent block means
decrease, the algorithm merges the blocks and recomputes their weighted
mean. A final pass measures residuals directly. External sorting preserves
the order across run boundaries and stores the block stack on disk.

## Why the maximum is below one

A constant fit at the mean projected distance is always allowed.
The triangle inequality bounds its squared normalized error by 1 − 2/n.
The [one-dimensional example](stress.md#bounds-at-a-fixed-sample-count)
attains the bound for secondary ties. The best nondecreasing fit assigns every pair the
value 2/n. Pairs of different observations at the same location count
in the fit. Self-pairs are excluded.

## Verification

The independent reference considers every contiguous partition of up
to ten ordered units. A unit is one original distance group for secondary
ties and one pair for primary ties. It keeps the smallest residual among
partitions with nondecreasing block means.

Both NumPy entry points run 25 examples each. Nine of the secondary
examples also have exact squared scores checked by Lean. The sharp
maximum theorem covers the secondary policy. Primary ties are checked
numerically.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/nm_stress.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/43cbfa4d31ab7b0810c178b217d9c7ba2963dcd4/src/zadu/measures/non_metric_stress.py)

## References

- [J. B. Kruskal (1964). Multidimensional Scaling by Optimizing Goodness of Fit to a Nonmetric Hypothesis](https://doi.org/10.1007/BF02289565). Pages 8–9 and p. 22, disparities and ties.
- [J. B. Kruskal (1964). Nonmetric Multidimensional Scaling: A Numerical Method](https://doi.org/10.1007/BF02289694). Section 8, pp. 126–128, treatment of ties.
