# Distance Consistency

The success fraction counts each row once. A row passes the strict test
when its own arithmetic mean is closer than every rival mean. The query
participates in its own mean. Squared Euclidean distances preserve all
strict comparisons and ties.

## P1. Sharp binary bound

[Binary.lean](Binary.lean) works in any finite dimension over a linearly
ordered field, including the reals. Let A and B be two nonempty classes of
sizes m and n, with distinct centers u and v. Then

```text
2 / (m + n) ≤ DSC ≤ 1.
```

The key identity is

```text
∑_{x in A} (‖x − v‖² − ‖x − u‖²) = m ‖u − v‖².
```

Expanding the squares cancels the cross term because the deviations
from u sum to zero. The right side is strictly positive, so at least
one row in A has a positive margin. Exchanging the classes gives a
second success. This argument requires distinct centers. If the two
centers coincide, every strict comparison fails.

For every m, n ≥ 1 the following one-dimensional construction attains
the bound. Repeated coordinates represent distinct rows.

| Class | One exceptional row | Other rows | Mean |
| --- | ---: | --- | ---: |
| A | 1 − 2m | m − 1 copies of 1 | −1 |
| B | 2n − 1 | n − 1 copies of −1 | 1 |

Only the two exceptional rows pass. No row lies on the boundary at zero.
Taking m = n gives 1/n. Over the reals, `balanced_small` proves that
for every ε > 0 some balanced example with no ties scores below ε.

## P2. Pairwise preservation and the all-class score

[Witness.lean](Witness.lean) uses rational arithmetic on these six rows.
Each row keeps its label. The three centers remain (0, 0), (2, 0) and
(0, 2). All three squared distances for each row are distinct in both
spaces. The last two columns rank the own center among all three centers.

| Class | Input | Projection | Input rank | Projected rank |
| --- | --- | --- | ---: | ---: |
| A | (2, 3) | (2, −2) | 3 | 2 |
| A | (−2, −3) | (−2, 2) | 1 | 2 |
| B | (−2, 0) | (5, 6) | 3 | 2 |
| B | (6, 0) | (−1, −6) | 1 | 2 |
| C | (0, −2) | (6, 5) | 3 | 2 |
| C | (0, 6) | (−6, −1) | 1 | 2 |

In the input, one row per class beats both rivals and the other loses
to both. In the projection each row beats exactly one rival. Each pair
still has two successes out of four, while the all-class count falls
from three to zero.

Lean computes both sets of strict scores from the coordinates. The
`reversal` theorem applies the [Label T&C definition](../LTNC/Bounds.lean)
to these pair scores. Every difference is zero, so both directional
scores equal one. This example separates the two questions even with
balanced classes, fixed centers and no distance ties.

## Reproduce

After [Lean setup](../README.md#reproduce), run from the checkout root

```sh
python -m verification.lean_dsc
python -m pytest -q verification/test_dsc.py
```

[Audit.lean](Audit.lean) reports dependencies of 13 declarations.
[Check.lean](Check.lean) checks that the two strict witness fixtures
match the proved coordinates and labels. It exports rational centers,
successful row IDs, all-class scores and every pair score in ascending
label-pair order. The [Python checker](../../lean_dsc.py) rebuilds
the same quantities from the [fixtures](../../fixtures/dsc.json) and
checks the [recorded evidence](evidence.json).

Each of the eleven layouts runs through both NumPy entry points under
two policies. The default `strict` requires a unique nearest own centroid.
The `first_label` option selects the smallest sorted label on a nearest tie. The
[tests](../../test_dsc.py) exercise relabeling, coincident centers,
unequal class sizes and the two Label T&C entry points. The Lean proofs
concern exact distances and do not establish numerical stability of
floating-point means or norms.
