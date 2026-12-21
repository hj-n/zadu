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

## Optimizing a projection

The experimental PyTorch interface minimizes a smooth approximation to
neighbor selection and ranking, with a positive-part penalty for continuity.
Use the exact scores to evaluate the resulting coordinates.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("tnc", k=10)], original)
projection, history = runner.optimize(
    init="pca", objective="mean", temperature=0.05, steps=100, return_history=True
)
scores = runner.measure(projection)[0]
```

For a trainable float32 or float64 PyTorch coordinate tensor `y`, use
`runner.loss(y, objective="mean", temperature=0.05)` and call
`.backward()` on the scalar. Both methods accept the same options.

| `objective` | Loss | Score keys in addition to `history["loss"]` |
| --- | --- | --- |
| `"trustworthiness"` | 1 − soft T | `soft_trustworthiness` |
| `"continuity"` | 1 − soft C | `soft_continuity` |
| `"mean"` (default) | Arithmetic mean of the two losses | Both keys |

A step that improves one direction can hurt the other. The history
includes the initial state and each update. Its soft scores can differ
from both exact scores, even for an identical input and projection.

### What the loss computes

Exclude the anchor from every row. Divide projected distances by their
row root mean square to obtain *z*. This makes `temperature` independent
of a uniform change in scale. Smaller positive temperatures sharpen the
rank transitions and can produce vanishing gradients. The default is 0.05.

For each anchor, choose a threshold *t* such that the projected membership
weights sum to *k*. Write σ for the logistic sigmoid and τ for temperature.

```text
a[j] = σ((t − z[j]) / τ)
r[j] = 1 + sum over other candidates l of σ((z[j] − z[l]) / τ)
T loss per row = sum_j a[j] P[j] / b
C loss per row = sum_j W[j] max(r[j] − k, 0) / b
```

Here *P* is the original positive rank excess and *W* is original
top-*k* membership. Use the same maximum *b* as above and average over
anchors. For `expected`, average each original quantity over its tie
interval. For `index`, resolve original ties by row ID. With either
policy, projected equal distances are treated symmetrically. As τ tends
to zero the losses approach the exact penalties for distinct projected
distances. Projected ties can invalidate this limit. For example, with
four equally spaced vertices of a regular simplex in both spaces and
*k* = 1, exact T and C are both 1 and both soft scores are 0.5.

The first derivative includes the moving threshold and the RMS divisor.
The implementation takes the zero subgradient at a zero distance or a
zero rank excess. A completely collapsed projection has no RMS scale.
First derivatives use CPU float64 or a supported [MPS kernel](index.md#training-devices).
On CPU, T stores a quadratic original penalty table. C alone
stores the original neighbors including boundary ties and compares them
against all candidates. For fixed embedding dimension this costs O(n²k)
per step without boundary ties, up to O(n³) with extensive ties.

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
