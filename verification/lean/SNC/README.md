# Steadiness and Cohesiveness

The proofs cover two normalization choices for the 2.0 reference calculation.
The input to each global score is a list of sampled group pairs. Each pair
contributes a block of corresponding similarities, one entry per cross-group
point pair. Its weight is the block length, |A| × |B|. A comparison may occur
more than once. Steadiness uses the original space first. Cohesiveness uses
the projection first and can have its own list of blocks.

## P1. A fixed scale bounds both global scores

[See `SNC.bounded`](Bounds.lean). Assume α > 0, similarities in [0, 1],
nonempty blocks and positive total weight. For each block, take the mean
similarity in each space and transform it with f(s) = 1/(α + s). The
directional loss is the positive part of the difference of those distances.

Each mean lies in [0, 1]. Since f is decreasing, the loss lies between
zero and B = f(0) − f(1) = 1/(α(1 + α)). Summing the inequalities with
block weights gives

```text
0 ≤ ∑ weight × loss ≤ B × ∑ weight.
```

Subtracting the ratio of these last two quantities from 1 gives a score in
[0, 1] without clipping. The proof holds over any linearly ordered field,
including the reals. A direction with no comparisons is outside its domain.

## P2. The largest observed pointwise change can be too small

[See `SNC.Witness.negative`](Witness.lean). Use five aligned points on a line,
k = 3 and α = 1/10. The two coordinate lists in row order are

```text
X = [124, 30,   9, 146, 128]
Y = [ 29, 30, 166,  41,   7]
```

Lean establishes that each anchor has distinct distances to the other rows.
It counts closer neighbors, assigns rank weights 3, 2, 1 and zero otherwise,
and computes the dot products with a zero diagonal. The off-diagonal maxima
used to scale the two matrices are 10 and 12. Fix A = {0} and B = {1, 2}
using zero-based row IDs. Only the denominator changes between scores.

| Cross-group point pair | Similarity in X | Similarity in Y |
| --- | ---: | ---: |
| (0, 1) | 3/10 | 5/12 |
| (0, 2) | 3/5 | 1 |
| Mean | 9/20 | 17/24 |

The group loss f(9/20) − f(17/24) = 620/1067 exceeds the maximum
pointwise change 35/62 over **all** five rows. Taking the reciprocal
after averaging similarities is nonlinear.

| Denominator | Value | Steadiness | Cohesiveness |
| --- | ---: | ---: | ---: |
| Observed pointwise maximum in each direction | 35/62 and 100/253 | −219/7469 | 1 |
| Theoretical maximum in both directions | 100/11 | 454/485 | 1 |

Exchanging X and Y exchanges the scores for these fixed groups. This also
gives a negative Cohesiveness example. The example makes no claim about
how often a walk and clustering algorithm will select these groups.

## Reproduce

From the repository root, run `python -m verification.lean_snc`.
The command builds the proofs, audits [dependencies](Audit.lean) and
evaluates [both directions](Check.lean). Python independently sorts the
neighbors and checks the [recorded fractions](evidence.json). The four
fixed-group cases cover both scales and both input orders. Separate
0.5.4 API checks replay the sampled partitions under the released policy.
The proofs do not cover random walks, cluster fitting or local scores.
