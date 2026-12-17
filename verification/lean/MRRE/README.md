# Mean Relative Rank Error in Lean

The [specification](../../metrics/mean_relative_rank_error.json) distinguishes
the fixed 0.5.4 formula from the two normalization choices in the development API.
The selected list supplies the denominator of each rank displacement. All
ranks use ascending row ID to break ties after removing the anchor.

| Property | Lean result |
| --- | --- |
| P1. Maximum error | [normalization](Maximum.lean) proves that no rank assignment exceeds the maximum over k + 1 cuts, and some assignment attains it. [theoretical_pos and two_rows](Score.lean) cover the divisor at the boundary. |
| P2. Range | [boundedness](Score.lean) gives local and global bounds in [0, 1] for `theoretical`. [paper_counterexample and theoretical_witness](Witness.lean) give exact global scores on the same rank assignment. |
| P3. Perfect agreement | [perfect and perfect_both](Score.lean) prove that either score equals 1 exactly when all selected ranks agree at every anchor. |
| P4. Direction | [duality](Score.lean) exchanges the false and missing scores by definition when the spaces are swapped. |
| P5. Rank sensitivity | [earlier_costs_more](Score.lean) proves that a fixed positive displacement contributes more at a smaller selected rank. |

## Finding the maximum

Fix an anchor and number its other rows by the selecting space’s ranks
`r = 1, …, n − 1`. Write `s(r)` for the corresponding rank in the other
space. Each contribution up to k is `|s(r) − r| / r`.

For every `m = 0, …, k`, try the permutation

- `s(r) = n − r` for `r ≤ m`,
- `s(r) = r − m` for `r > m`.

Take the largest of the k + 1 resulting errors. The search covers all
possible maxima because a maximizer has the following structure.

1. At a selected position r, an assigned rank at least r must be the
   largest available. Otherwise a swap with a larger remaining rank
   increases that contribution by the full swap distance divided by r.
   The later position has smaller weight, so its loss cannot offset the
   gain. The analogous argument applies to the smallest available rank
   when the assigned rank is below r. See [the exchange proof](Exchange.lean).
2. A rank below its position cannot precede a selected rank at or above
   its position. Swapping them strictly increases total error. Hence all
   choices of a largest remaining rank come first.
3. Counting the available ranks gives exactly the two expressions above.
   The remaining unselected ranks can be filled in ascending order.
   This proves sharpness per anchor, without requiring the same optimum
   at every anchor of an arbitrary Euclidean data set.

## Reproducing the 30-row counterexample

Use `k=20`. At every anchor the original ranks in projected order are
`29, 28, …, 18, 1, 2, …, 17`. This is the cut `m=12`. The exact
`mrre_false` results are

| Normalization | Divisor | Global and local scores |
| --- | ---: | ---: |
| `paper` | 17273270389 / 232792560 | −193310915 / 17273270389 |
| `theoretical` | 242591407 / 3233230 | 0 |

[Witness.lean](Witness.lean) proves both results for any collection of
rank rows satisfying that relation. The proof uses kernel reduction for
the finite rational calculations. The [fixture generator](../../mrre_witness.py)
constructs integer coordinates. The [regression test](../../test_mrre.py)
checks the rank relation at all 30 anchors using exact squared distances,
excludes ties and evaluates both NumPy entry points at their default k.
This is a constructed example. It does not estimate how often negative
scores occur in practice.

From a checkout with the [Lean environment](../README.md#reproduce) ready, run

```bash
python -m verification.lean_mrre
python -m pytest -q verification/test_mrre.py
```

The first command audits [axiom dependencies](Audit.lean), evaluates
[the Lean definitions](Check.lean) on seven inputs under both formulas,
and checks the [recorded fractions](evidence.json). Small examples use
independent exhaustive permutation search. The 30-row example uses
the proved maximizing cut. Both the direct function and the NumPy runner
check all seven inputs under both normalizations, including the two-row
boundary. This gives 28 comparisons covering local and global outputs.

After reviewing any change, regenerate the evidence with
`python -m verification.lean_mrre --record`. The fresh build and checks
must pass before the file is replaced. Ordinary Python tests read the
recorded exact targets without requiring Lean.
