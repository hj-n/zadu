# Neighborhood Hit in Lean

For each of n rows, take the k nearest other row IDs in the projection,
where `1 ≤ k < n`. Each anchor contributes the fraction of these IDs
that share its label. NH is the mean over anchors. The [executable](Check.lean)
uses integer squared distances and the [shared rank definition](../TNC/Order.lean)
with ascending row ID to break ties. The proofs apply to any fixed
ranking of distinct non-self candidates and labels with decidable equality.

## Four properties

| Property | Lean declarations | Guarantee |
| --- | --- | --- |
| P1. Class-size bounds | [class_bounds, unit_interval, bounds](Score.lean) | In a class of size s, each local score lies between `max(0, k − (n − s)) / k` and `min(k, s − 1) / k`. Local and global scores lie in [0, 1]. |
| P2. Extremes | [perfect_iff, zero_iff, single_class, unique_labels](Score.lean) | NH equals 1 exactly when every directed edge joins equal labels. It equals 0 exactly when every edge joins different labels. A single class gives 1 and distinct labels on every row give 0. |
| P3. Chance expectation | [full_row, full, shuffled_eq_full, chance](Chance.lean) | With the neighbor graph fixed, the average over all label permutations equals NH at k = n − 1. Its value depends only on the class counts. |
| P4. Invariances | [rename, membership_invariance, original_independence](Score.lean) | Injective renaming of labels and rank changes preserving each top-k set leave NH unchanged. Independence of the original input follows directly from the definition of `evaluate`. |

## Why the expected score is independent of k

The experiment permutes the entries of the label vector with equal weight
on all n! permutations. Repeated labels give each distinct assignment the
same multiplicity. For a fixed anchor, swapping two candidate positions
pairs the permutations for one candidate with those for the other. The
average match indicator is therefore identical for all non-self candidates.
Averaging it over k neighbors gives the same value as averaging over all
n − 1. No independence of adjacent edges is assumed.

At full size every member of class c sees exactly `n_c − 1` matches.
Grouping by label gives `sum_c n_c (n_c − 1) / (n (n − 1))`. With class
sizes 9 and 1, the expectation is 4/5. Individual scores can still vary
with k. The [recorded example](evidence.json) gives 9/10, 43/50 and 4/5
at k = 1, 5 and 9 respectively. ZADU reports the unadjusted score.

Renaming a class consistently preserves every equality comparison.
Permuting labels between rows generally changes those comparisons. Also,
changing row order can change membership when the cutoff falls in a tie.

## Reproduce

After [setting up Lean](../README.md#reproduce), run from the repository root

```bash
python -m verification.lean_nh
python -m pytest -q verification/test_nh.py
```

The first command builds the proofs, [audits dependencies](Audit.lean)
and checks [exact fractions](evidence.json) against an independent Python
calculation. For up to six rows both languages enumerate all permutations.
Larger inputs store `null` in `shuffled` and still check the formula and
the full-neighborhood score. The [tests](../../test_nh.py) also enumerate all
ten distinct placements of a singleton class for all nine valid k values.

The [numerical report](../../results/nh.json) covers 17 inputs through
both the direct function and NumPy runner with `tie_method="index"`,
including every pointwise score.
Separate tests exercise all 16 binary labelings of four layouts at all
three neighborhood sizes and change the original coordinates in the runner.
The mathematical proofs do not cover NumPy rounding or caller-supplied
neighbor arrays. After a reviewed change, use
`python -m verification.lean_nh --record` to refresh the exact evidence.
