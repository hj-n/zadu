# Local Continuity Meta-Criteria in Lean

For each anchor, let `m = n − 1` and `1 ≤ k ≤ m`. The two sets A and B
contain the k closest non-self row IDs in the original and projected
spaces. The [score](Score.lean) averages `|A ∩ B| / k − k / m` over anchors.
The [executable](Check.lean) uses integer squared distances and orders
equal distances by row index using the [shared rank definition](../TNC/Order.lean).

## Four properties

| Property | Lean declarations | Result |
| --- | --- | --- |
| P1. Chance correction | [expected_overlap, chance_zero, global_chance_zero](Chance.lean) | For fixed A and uniform B among all k-subsets, the expected intersection size is k²/m. The adjusted expectation is zero at each anchor and hence on average. |
| P2. Sharp bounds | [local_bounds, bounds, endpoints, floor_bound, full](Score.lean) | Both scores lie between `max(0, 2k − m) / k − k / m` and `1 − k / m`. Both endpoints are attainable over rankings. Scores are at least −1/2 and vanish at k = m. |
| P3. Maximum | [local_max_iff, max_iff](Score.lean) | The local score reaches its maximum exactly when A = B. The global maximum is equivalent to equality at every anchor. |
| P4. Symmetry and membership | [symmetry, membership_invariance](Score.lean) | Exchanging spaces preserves the score. Changing any ranks while keeping the two top-k sets fixed at every anchor also preserves it. |

### Why these bounds and this baseline?

Each member of A occurs in exactly `choose(m − 1, k − 1)` of the
`choose(m, k)` possible draws. Summing these counts over A gives the
total overlap across all draws. The proof uses a finite average and
requires no independence between anchors. A projection algorithm need
not sample neighborhoods uniformly.

At most m distinct IDs can appear in the union, forcing at least
`max(0, 2k − m)` shared IDs. Reversing the non-self ranks at every
anchor attains this minimum. Keeping every ranking attains the maximum.
The witnesses are rank assignments. The theorem does not require that
every assignment be realizable in a given Euclidean dimension.

### Ties at the cutoff

For k = 1, take three observations with (original, projected) coordinates
A = (0, 0), B = (1, 1), C = (4, −1). A's original neighbor is B. In
projection B and C tie for first place at A. The order A, B, C selects B
and gives a global score of 1/6. The order A, C, B selects C and gives
−1/6. The two [fixtures](../../fixtures/lcmc.json) change membership,
so P4 does not imply invariance under this permutation.

## Reproduce

After [setting up Lean](../README.md#reproduce), run from the repository root

```bash
python -m verification.lean_lcmc
python -m pytest -q verification/test_lcmc.py
```

The first command builds the proofs, [audits dependencies](Audit.lean)
and evaluates 11 inputs. An independent Python reference checks the
[exact fractions](evidence.json) and both endpoints. The direct function
and the NumPy runner each return global and pointwise values, compared
against those fractions with absolute tolerance `1e-14`. These numerical
checks cover the inputs tested. The proofs concern the mathematical
score and do not cover floating-point arithmetic.

Run `python -m verification.lean_lcmc --record` to refresh the evidence
after a reviewed change. See the [numerical report](../../results/lcmc.json)
for both development entry points with `tie_method="index"`.
