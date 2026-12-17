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

The default `k=20` needs at least 21 rows. Use an integer `1 <= k < n`.
Each row excludes itself. Other rows with the same coordinates remain eligible.
The only supported tie policy is `tie_method="index"`, which breaks ties by
ascending row index.

Set `return_local=True` on the runner for `local_mrre_false` and `local_mrre_missing`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

For each anchor, order the other *n* − 1 rows in each space. At position *r* of the selected list, let *s* be the same observation’s rank in the other space. Both ranks start at 1.

The row error is E = ∑<sub>r=1…k</sub> |s − r| / r. By default B is the maximum row error over all distinct opposing ranks. The paper option uses B = ∑<sub>r=1…k</sub> |n + 1 − 2r| / r. Average 1 − E/B over anchors. Selecting projected neighbors gives the false direction. Selecting original neighbors gives the missing direction.

Swapping the first two neighbors adds 1 + 1/2 to the unscaled error. The same swap farther down the list costs less.

## Score range and normalization

A value of 1 requires agreement of order as well as membership. Both the
standalone function and the runner accept these choices in the development version.

| Choice | Divisor | Score range |
| --- | --- | --- |
| `normalization="theoretical"` (default) | Largest attainable weighted error over all rank permutations | [0, 1] |
| `normalization="paper"` | Published 2007/2009 divisor used in 0.5.4 | At most 1, with negative values possible |

To reproduce the published normalization, pass the option explicitly.

```python
from zadu.measures import mean_relative_rank_error

scores = mean_relative_rank_error.measure(
    original, projection, k=10, normalization="paper"
)
```

To find the exact maximum, consider each cut `m` from 0 to `k`. The first
`m` positions receive the largest ranks in descending order (`s = n − r`).
The remaining positions receive the smallest ranks in ascending order
(`s = r − m`). Take the largest row error over these cuts. When `n=2` and
`k=1` the only rank always agrees, so the score is 1 even though the
maximum error is zero.

### A reproducible negative score

Take 30 points and the default `k=20`. In the
[verification case](../correctness/index.md#mean-relative-rank-error),
the original ranks in projected order are `29, 28, …, 18, 1, 2, …, 17`
at every anchor. The coordinates are Euclidean and all distances from each
anchor are distinct. The weighted error attains its maximum at `m=12`.

The default gives **0** for every `local_mrre_false` and the global
`mrre_false`. With `normalization="paper"`, the same error exceeds the
published divisor. Each of these scores is then `−193310915 / 17273270389`,
approximately **−0.01119**. The sign follows from the exact fractions.
ZADU preserves the negative result.

## Verification

The [verification results](../correctness/index.md#mean-relative-rank-error)
cover five Lean properties and the separate checks of global and pointwise
Python results. Run `python -m verification.lean_mrre` from a source checkout
with the Lean toolchain installed. The exact proof and reproduction steps
are in `verification/lean/MRRE/README.md`.

[0.5.4 implementation of the published normalization](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/mean_relative_rank_error.py)

## References

- [John A. Lee, Michel Verleysen (2007). Method comparisons](https://doi.org/10.1007/978-0-387-39351-3_6). Chapter 6, §6.3.1, p. 214, equations (6.3)–(6.5).
- [John A. Lee, Michel Verleysen (2009). Quality assessment of dimensionality reduction: Rank-based criteria](https://doi.org/10.1016/j.neucom.2008.12.017). Section 3, co-ranking expressions in equations (10)–(11).
