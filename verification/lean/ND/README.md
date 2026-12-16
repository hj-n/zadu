# Neighbor Dissimilarity in Lean

## P3. What does zero mean?

Fix the graph mode, aligned row IDs and a common `1 ≤ k < n`. Each row
selects its k closest other rows. In directed mode these are its neighbors.
In undirected mode add every row that selected the anchor. All edges
are binary. The [executable](Check.lean) breaks distance ties by row ID.

Let C count the common neighbors of each pair of distinct rows within
one space, with zeros on the diagonal, and set S = C/k. For D = Sₓ − Sᵧ,
the [score](Score.lean) is the square root of the larger of the sums of
squares of its positive and negative parts. Both sums include the full
matrix. Each vanishes exactly when the corresponding entrywise
inequality holds. Together the inequalities force Sₓ = Sᵧ.

- `ND.zero_iff` proves that ND = 0 exactly when Sₓ = Sᵧ.
- `ND.zero_iff_counts` gives the equivalent integer test Cₓ = Cᵧ for valid k.

## A counterexample with no distance ties

The [witness](Witness.lean) uses k = 1 and squared distances on the real
line with integer coordinates. The rows have the same identities in both
spaces.

| Row | Original coordinate | Projected coordinate | Original nearest row | Projected nearest row |
| --- | ---: | ---: | --- | --- |
| A | 0 | 0 | B | C |
| B | 1 | 7 | A | D |
| C | 7 | 1 | D | A |
| D | 9 | 9 | C | B |

Every row gets a different neighbor. In either space each neighbor ID
occurs exactly once, so no two distinct rows share a neighbor. Both
cleared matrices are zero. The pairs are mutual, so the example also
works for the undirected union.

`ND.no_ties` verifies that every anchor sees distinct distances to the
other rows. `ND.counterexample` proves that all four neighbor sets change
and ND is zero in both modes. Lean checks the pairings from the coordinates
using kernel reduction. The example establishes that ND cannot certify
preservation of the original neighbor lists.

## Reproduce

After [setting up Lean](../README.md#reproduce), run from the repository root

```bash
python -m verification.lean_nd
python -m pytest -q verification/test_nd.py
```

The verifier builds the proofs, [audits dependencies](Audit.lean) and
checks the [recorded evidence](evidence.json) against independent Python
sets and exact fractions. It compares changed neighbor sets, equality
of the cleared counts and the rational squared score on eight inputs.
The [released API checks](../../results/nd.json) cover six undirected
inputs via both the direct function and NumPy runner. The two directed
inputs exercise the 2.0 reference only.

Zero must match exactly. For a nonzero score, the verifier squares the
endpoints of a nonnegative tolerance interval and checks that it contains
the exact squared target. The reported error uses a high-precision decimal
square root. The formal theorem concerns the mathematical definition.
The numerical checks cover the tested inputs. Run
`python -m verification.lean_nd --record` to refresh the exact evidence
after a reviewed change.
