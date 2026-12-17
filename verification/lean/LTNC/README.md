# Label Trustworthiness and Continuity

## P1. Joint bounds

Let K ≥ 2 be the number of observed classes. Each space assigns a value
in [0, 1] to each unordered pair of labels. Give all P = K(K − 1)/2 pairs
the same weight, including unchanged pairs. Label trustworthiness (LT)
subtracts the mean positive decrease from one. Label continuity (LC)
does the same for increases.

[Bounds.lean](Bounds.lean) proves the following inequalities together
for any linearly ordered field, including the reals and rationals.

```text
0 ≤ LT ≤ 1               0 ≤ LC ≤ 1
LT + LC ≥ 1              max(LT, LC) ≥ ⌈P/2⌉ / P
```

1. `pair_count` counts the two-element subsets of the K observed labels.
2. `loss_le_count` bounds each total penalty by the number of pairs
   contributing a positive penalty in that direction.
3. `count_budget` proves that the two sets of charged pairs are disjoint.
   Together they contain at most P pairs.
4. `joint_bounds` uses the total budget to bound the sum. At least one
   direction charges at most ⌊P/2⌋ pairs. Its score is at least
   1 − ⌊P/2⌋/P = ⌈P/2⌉/P.

The final bound is tight for arbitrary bounded pair tables. Set
⌊P/2⌋ pairs to change from 1 to 0 and the rest from 0 to 1.
A particular validation measure can restrict which tables are realizable.

## Three classes

Use two points per class. In X, classes A and B both occupy (−1, 1)
on the line and C occupies (9, 11). In Y, A and C occupy (−1, 1)
and B occupies (9, 11). Under strict nearest-centroid scoring, coincident
centroids give zero successes. The other pairs are perfectly separated.

| Pair | X | Y | LT penalty | LC penalty |
| --- | ---: | ---: | ---: | ---: |
| A, B | 0 | 1 | 0 | 1 |
| A, C | 1 | 0 | 1 | 0 |
| B, C | 1 | 1 | 0 | 0 |

Both scores equal 2/3, attaining the larger-score bound. With 0.5.4
ties go to the first label, so each tied pair scores 1/2 and both
outputs equal 5/6. The bound applies to both conventions.

## Reproduce

After [setting up Lean](../README.md#reproduce), run from the repository root

```bash
python -m verification.lean_l_tnc
python -m pytest -q verification/test_l_tnc.py
```

The [audit](Audit.lean) checks four declarations for this single property.
The theorem takes bounded pair scores as inputs. [Check.lean](Check.lean)
computes rational centroid distances on integer coordinates to exercise
the aggregation. The [Python verifier](../../lean_l_tnc.py) compares
squared distances by cross multiplication and checks the pair count,
directional counts, scores and lower bound in the [evidence](evidence.json).

Nine layouts run through both NumPy entry points with strict DSC,
first-label accuracy and the author scale. For the author cases Lean
transforms each pair value before aggregation. Python independently
applies 2s − 1 to each final first-label score s. These cases have
`lower: null` because a negative pair score breaks the theorem’s premise.
The [numerical report](../../results/l_tnc.json) also includes six CH-A calls
outside this proof.
No theorem here establishes the range of a class validation measure or
the correctness of floating-point code. Refresh reviewed evidence with
`python -m verification.lean_l_tnc --record`.
