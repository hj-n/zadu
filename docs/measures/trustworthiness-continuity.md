# Trustworthiness and Continuity

A projection can make distant observations look close together. It can also
separate observations that were close in the original data. Use `tnc` to
measure both effects at the same neighborhood size.

| Score | Question | What lowers it? |
| --- | --- | --- |
| `trustworthiness` | Can I trust the neighbors I see? | A new neighbor ranked far away in the original data. |
| `continuity` | Can I still find the original neighbors? | An original neighbor ranked far away in the projection. |

Both scores range from **0 to 1**. A score of 1 in both directions means
that every row kept its set of `k` nearest neighbors. Distances and the order
within each set can still change.

## Try it on four observations

Each row identifies the same observation in both arrays. The first row
moves from having row 1 as its nearest neighbor to having row 3.
Row numbers start at zero.

```python
import numpy as np
from zadu import ZADU

original = np.array([[0., 0.], [1., 0.], [3., 0.], [7., 0.]])
projection = np.array([[0.], [3.], [7.], [1.]])

specs = [{"id": "tnc", "params": {"k": 1}}]
runner = ZADU(specs, original, return_local=True)
scores, local = runner.measure(projection)

print(scores[0])
print(local[0]["local_trustworthiness"])
print(local[0]["local_continuity"])
```

```text
{'trustworthiness': 0.25, 'continuity': 0.5}
[0. 0. 1. 0.]
[0.5 0.5 1.  0. ]
```

For row 0, the new neighbor ranked third in the original data. Its penalty
is 3 − 1 = 2. The lost neighbor ranks second in the projection. Its penalty
is 2 − 1 = 1. This explains why the two scores can differ even though every
gained neighbor replaces exactly one lost neighbor.

| Row | Gained | Lost | Trustworthiness penalty | Continuity penalty |
| --- | --- | --- | ---: | ---: |
| 0 | 3 | 1 | 2 | 1 |
| 1 | 3 | 0 | 2 | 1 |
| 2 | — | — | 0 | 0 |
| 3 | 0 | 2 | 2 | 2 |
| **Total** | | | **6** | **4** |

The largest penalty per row is 2. Over four rows the divisor is 8.
Trustworthiness is **1 − 6/8 = 0.25** and continuity is **1 − 4/8 = 0.5**.

## Choosing a neighborhood

- `k` is the number of neighbors per row. In ZADU 0.5.4, use an integer
  with `1 <= k < n / 2`. The default `k=20` requires at least 41 rows.
- Use matching row order and finite two-dimensional arrays. The number of
  features can differ between the arrays. The example uses Euclidean distance.
- Each row excludes itself. Other rows with the same coordinates remain
  eligible. Equal computed distances are ordered by ascending row index.
  Keep row order fixed when comparing projections with ties.
- Compare projections at the same `k`. To study several scales, evaluate
  each projection at each chosen `k` and report the neighborhood sizes.

With the default `return_local=False`, use
`ZADU(specs, original).measure(projection)[0]` for the two global scores.
With `return_local=True`, each [pointwise array](../guides/local-scores.md)
has shape `(n,)` in input row order. Its mean gives the global score.

## Definition

For an anchor *i*, rank the other *n* − 1 rows in each space, starting at
1 for the nearest. Write *r*<sub>X</sub>(*i*, *j*) for the original rank
of row *j* and *r*<sub>Y</sub>(*i*, *j*) for its projected rank.

Let *U*<sub>i</sub> be the rows in the projected top *k* only and
*V*<sub>i</sub> the rows in the original top *k* only.
For the supported range of *k*, the largest row penalty is
*b* = *k*(2*n* − 3*k* − 1) / 2. It is the sum of the excess ranks of
the *k* farthest rows.

| Row score | Formula |
| --- | --- |
| Trustworthiness | T<sub>i</sub> = 1 − (1 / b) ∑<sub>j ∈ U<sub>i</sub></sub> (r<sub>X</sub>(i, j) − k) |
| Continuity | C<sub>i</sub> = 1 − (1 / b) ∑<sub>j ∈ V<sub>i</sub></sub> (r<sub>Y</sub>(i, j) − k) |

Average each column of row scores over all *n* anchors.
Swapping the spaces exchanges the scores when their distance orders travel
with them.

## Verification

The [verification status](../correctness/index.md#trustworthiness-and-continuity)
covers the example above, both output directions and both pointwise arrays.
The [direct function](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/trustworthiness_continuity.py#L11)
and the standard runner are checked separately.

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
