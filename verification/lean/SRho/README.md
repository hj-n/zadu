# Spearman correlation of pair distances

## P1. Correlation approaching one with zero nearest-neighbor overlap

For every ε > 0, there is a threshold G such that every integer g ≥ G
gives 3g aligned observations with 1 − ε < ρ < 1 and zero preserved
nearest neighbors. Each row has a unique nearest neighbor in each
space. Equal distances across different pairs receive average ranks.

### Coordinates and pairs

[Geometry.lean](Geometry.lean) indexes observations by a group i from
0 through g − 1 and a slot from 0 through 2. Add 10i to each coordinate
in the following table.

| Slot | 0 | 1 | 2 |
| --- | ---: | ---: | ---: |
| Input offset | 0 | 1 | 3 |
| Projected offset | 0 | 3 | 1 |
| Nearest input slot | 1 | 0 | 1 |
| Nearest projected slot | 2 | 2 | 0 |

Every row has a unique closest neighbor within its triple at distance
at most 2. Other triples are at least 7 units away. The two maps
disagree in all slots. `changed` proves that no row retains its neighbor.

Order each pair by group, then by slot within a group. This covers the
strict upper triangle. For a group index difference k, both lengths
lie in [10k − 3, 10k + 3]. Therefore two pairs with different k keep
their relative order. Swapping the last two slots in every group
permutes the pair lengths. `perm_ok` handles the reordering of endpoints
within a triple.

### Average ranks and the error bound

[Ranks.lean](Ranks.lean) assigns each pair a value A equal to the number
of shorter pairs minus the number of longer pairs. If m is the number
of pairs and R the average rank, then A = 2R − (m + 1). Ties contribute
zero to the difference. `mean_midrank` proves that the mean rank is
(m + 1)/2. `pearson_midrank` verifies that correlating A with its
projected counterpart B gives exactly Pearson correlation of the two
average-rank vectors.

The permutation preserves the sum of squares. Write

```text
S = ∑ A² = ∑ B²
D = ∑ (A − B)²
ρ = 1 − D/(2S)    when S > 0.
```

The first two rows in the first triple have distance 1 before projection
and 3 after it. Their rank changes, so D > 0. For a fixed group difference
k, the first group and the two slots determine a pair. This leaves at most
9g pairs whose comparisons can change for a given pair. Each comparison
changes A by at most 2. Thus |A − B| ≤ 18g. Counting at most 9g² pairs
gives D ≤ 2916g⁴.

### Lower bound on S and convergence

[Limit.lean](Limit.lean) takes n = ⌊g/8⌋ for g ≥ 8. Consider the 9n²
pairs joining the first n groups to the last n. Each has group difference
strictly greater than g − 2n.

- Every pair from groups [0, 3n) to [3n, 6n) is shorter. This supplies
  at least 81n² shorter pairs.
- Every longer pair must join the first 2n groups to the last 2n.
  This allows at most 36n² longer pairs.

Hence A ≥ 45n² on all 9n² selected pairs, so S ≥ 18225n⁶. Combining
the bounds with g ≤ 16n gives 0 < 1 − ρ < 5300/n². The constant is
deliberately loose. For every ε > 0 the bound eventually falls below ε.
`near_one` combines this conclusion with the two strict neighbor maps
and the zero count of preserved neighbors.

### Reproduce

After [Lean setup](../README.md#reproduce), run from the checkout root

```sh
python -m verification.lean_srho
python -m pytest -q verification/test_srho.py
```

[Audit.lean](Audit.lean) reports dependencies of 24 declarations.
[Check.lean](Check.lean) compares squared integer lengths, which preserve
all distance orderings and ties. It exports the three integer products
∑ A², ∑ B² and ∑ AB, the pair count and every row's nearest neighbors.
The [Python checker](../../lean_srho.py) independently builds tied rank
blocks and checks the [recorded evidence](evidence.json). It compares
the exact signed square ρ|ρ| with the signed squares of both tolerance
endpoints, retaining the sign even for negative correlations.

The [API report](../../results/srho.json) covers 12 inputs, including
the construction with 6, 15, 30 and 60 rows, joint row permutation,
perfect reversal and a nonlinear change preserving ranks. The [tests](../../test_srho.py)
also exercise 150 and 300 rows through both NumPy entry points. These
numerical checks cover specific inputs. The general result uses exact
arithmetic.
