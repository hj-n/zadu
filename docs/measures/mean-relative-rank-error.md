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

## Score range and normalization

ZADU 0.5.4 uses the divisor above for every call. **Scores can be negative.**
A value of 1 means every selected neighbor has the same rank in the other
space. This requires agreement of order as well as membership.

### A reproducible negative score

Take 30 points and the default `k=20`. At every anchor, read the original
ranks in projected order. In the [verification case](../correctness/index.md#mean-relative-rank-error)
they are `29, 28, …, 18, 1, 2, …, 17`. The coordinates are Euclidean and
all distances from each anchor are distinct. The weighted error exceeds
the divisor, so every `local_mrre_false` and the global `mrre_false` equal
`−193310915 / 17273270389`, approximately **−0.01119**. The result follows
from the exact fractions before any floating-point rounding.

### Normalization in the 2.0 design

| Choice | Definition | Score range |
| --- | --- | --- |
| `normalization="theoretical"` (default) | Divide by the largest possible weighted error over all rank permutations. | [0, 1] |
| `normalization="paper"` | Use the 2007/2009 divisor above, as in 0.5.4. | At most 1, with negative values possible |

These options are evaluated in the verification project. The 0.5.4 Python
API does not accept a `normalization` argument.

To find the exact maximum, try each cut `m` from 0 to `k`. Assign the
first `m` selected positions the largest ranks in descending order. Fill
the remaining positions with the smallest ranks in ascending order.
Evaluate the weighted error at each cut and use the largest value.
In the 30-point case, `m=12` attains that maximum, giving a
`theoretical` score of 0. With only two observations, the only possible
rank stays fixed. The maximum error is zero and the design returns 1.

## Verification

The [verification results](../correctness/index.md#mean-relative-rank-error)
cover five Lean properties and the separate checks of global and pointwise
Python results. Run `python -m verification.lean_mrre` from a source checkout
with the Lean toolchain installed. The exact proof and reproduction steps
are in `verification/lean/MRRE/README.md`.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/mean_relative_rank_error.py)

## References

- [John A. Lee, Michel Verleysen (2007). Method comparisons](https://doi.org/10.1007/978-0-387-39351-3_6). Chapter 6, §6.3.1, p. 214, equations (6.3)–(6.5).
- [John A. Lee, Michel Verleysen (2009). Quality assessment of dimensionality reduction: Rank-based criteria](https://doi.org/10.1016/j.neucom.2008.12.017). Section 3, co-ranking expressions in equations (10)–(11).
