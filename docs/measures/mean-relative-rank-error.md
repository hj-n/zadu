# Mean Relative Rank Error

Two projections can keep exactly the same neighbors yet disagree about which one
is closest. MRRE assigns more weight to changes near the top of each list.

Both outputs are preservation scores. Higher is better, with 1 for perfect rank agreement. Use `mrre_false` to inspect the projected list and `mrre_missing` to inspect the original list. A neighbor contributes even when it appears in both lists.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "mrre", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Use an integer `1 <= k < n`. The default is `k=20`. Each row excludes itself. Equal distances are ordered by row index.

Set `return_local=True` on the runner for `local_mrre_false` and `local_mrre_missing`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

For each anchor, order the other *n* − 1 rows in each space. At position *r* of
the selected list, let *s* be the same observation’s rank in the other space. Both
ranks start at 1.

The row error is E = ∑<sub>r=1…k</sub> |s − r| / r. Its divisor is B = ∑<sub>r=1…k</sub> |n + 1 − 2r| / r. Average 1 − E/B over anchors. Selecting projected neighbors gives the false direction. Selecting original neighbors gives the missing direction.

Swapping the first two neighbors adds 1 + 1/2 to the unscaled error. The same swap
farther down the list costs less.

## Verification

The reference looks up row identities in sorted lists and sums rational rank
ratios. It checks both directional means and their per-row values.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/mrre.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/mean_relative_rank_error.py)

## References

- [John A. Lee, Michel Verleysen (2007). Method comparisons](https://doi.org/10.1007/978-0-387-39351-3_6). Chapter 6, §6.3.1, p. 214, equations (6.3)–(6.5).
- [John A. Lee, Michel Verleysen (2009). Quality assessment of dimensionality reduction: Rank-based criteria](https://doi.org/10.1016/j.neucom.2008.12.017). Section 3, co-ranking expressions in equations (10)–(11).
