# Trustworthiness and Continuity

A projection can make distant observations look close together. It can also
separate observations that were close in the original data. Use `tnc` to
measure both effects at the same neighborhood size.

| Score | Question | What lowers it? |
| --- | --- | --- |
| `trustworthiness` | Can I trust the neighbors I see? | A new neighbor ranked far away in the original data. |
| `continuity` | Can I still find the original neighbors? | An original neighbor ranked far away in the projection. |

Both scores range from **0 to 1**. A score of 1 in both directions means
that each row kept its `k` nearest neighbors under every priority order in use. Distances and the order
within each set can still change.

## Choosing a neighborhood

- Use an integer `1 <= k <= n - 2`. The default `k=20` needs at least 22 rows.
  At `k=n-1` every other row belongs to both sets and the divisor would be zero.
- Use matching row order and finite two-dimensional arrays. The number of
  features can differ between the arrays. Distances are Euclidean by default.
- Each row excludes itself. Other rows with the same coordinates remain
  eligible. Set `tie_method` to choose how equal distances are handled.
- Compare projections at the same `k`. To study several scales, evaluate
  each projection at each chosen `k` and report the neighborhood sizes.

Use the arrays from the [quickstart](../getting-started/quickstart.md) to compute both scores.

```python
from zadu import ZADU

specs = [{"id": "tnc", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Set `return_local=True` on the runner to get
[`local_trustworthiness` and `local_continuity`](../guides/local-scores.md).
Each array has shape `(n,)` in row order. Its mean gives the global score.

## Ties

The default `tie_method="expected"` averages the penalty over uniformly
ordered candidates at each anchor. Both spaces use **the same priority**
to resolve ties before selecting neighbors. This ZADU convention gives
identical inputs a perfect score even when all observations coincide.
The implementation counts possible orders deterministically. It does not
sample permutations or assign average ranks before choosing neighbors.

Use `{"id": "tnc", "params": {"k": 10, "tie_method": "index"}}` for the
row-index policy used by 0.5.4. Smaller row IDs win ties. Reordering rows
can change the result. Without ties, both policies agree. The NumPy
implementation refines ambiguous distance comparisons using the input
coordinates, so rounded near-ties can differ from older versions.

The direct function accepts the same `tie_method` keyword. Precomputed
`knn_ranking_info` and `rank_comparisons` require `"index"` because they
do not record complete distance ties.

## Definition

For an anchor *i*, rank the other *n* − 1 rows in each space, starting at
1 for the nearest. Write *r*<sub>X</sub>(*i*, *j*) for the original rank
of row *j* and *r*<sub>Y</sub>(*i*, *j*) for its projected rank.

Let *U*<sub>i</sub> be the rows in the projected top *k* only and
*V*<sub>i</sub> the rows in the original top *k* only.
At most min(*k*, *n* − 1 − *k*) neighbors can change. Sum that many
largest rank excesses to obtain the maximum penalty per row.

| Neighborhood | Maximum penalty *b* |
| --- | --- |
| 2*k* < *n* | *k*(2*n* − 3*k* − 1) / 2 |
| 2*k* ≥ *n* | (*n* − *k*)(*n* − *k* − 1) / 2 |

For each priority order, compute the two row scores.

| Row score | Formula |
| --- | --- |
| Trustworthiness | T<sub>i</sub> = 1 − (1 / b) ∑<sub>j ∈ U<sub>i</sub></sub> (r<sub>X</sub>(i, j) − k) |
| Continuity | C<sub>i</sub> = 1 − (1 / b) ∑<sub>j ∈ V<sub>i</sub></sub> (r<sub>Y</sub>(i, j) − k) |

Average over the chosen tie policy, then over all *n* anchors.
Swapping the spaces exchanges the scores when their distance orders travel
with them.

## Verification

The [verification status](../correctness/index.md#trustworthiness-and-continuity)
lists six properties proved in Lean and the numerical checks for both
global scores and both pointwise arrays. The direct function and runner
are checked separately against exact rational values for both tie policies.

## References

- Jarkko Venna and Samuel Kaski (2001).
  [Neighborhood Preservation in Nonlinear Projection Methods: An Experimental Study](https://doi.org/10.1007/3-540-44668-0_68).
  ICANN, pp. 485–491. [Section 2, p. 487, equations (1) and (2)](https://link.springer.com/content/pdf/10.1007/3-540-44668-0_68.pdf#page=3)
  define both directions. Footnote 1 gives the neighborhood restriction.
- Jarkko Venna and Samuel Kaski (2005).
  [Local Multidimensional Scaling with Controlled Tradeoff Between Trustworthiness and Continuity](https://research.cs.aalto.fi/pml/papers/wsom05_lmds.pdf#page=2).
  Section 2.1 and [Figure 1](https://research.cs.aalto.fi/pml/papers/wsom05_lmds.pdf#page=5)
  identify the two scores by their paired names.
- Jarkko Venna and Samuel Kaski (2006).
  [Local multidimensional scaling](https://doi.org/10.1016/j.neunet.2006.05.014).
  *Neural Networks* 19(6–7), pp. 889–899.
- Jarkko Venna (2007).
  [Dimensionality Reduction for Visual Exploration of Similarity Structures](https://aaltodoc.aalto.fi/handle/123456789/2875).
  Section 3.3, pp. 40–41, equations (20)–(22) give both normalization regimes.
