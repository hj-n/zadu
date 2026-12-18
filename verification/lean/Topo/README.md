# A zero Topographic Product with no preserved neighbors

[Topo.witness](Score.lean) gives one counterexample family. For every integer
k ≥ 1 it constructs two aligned, tie-free planar point sets on N = (k + 1)²
observations. Each point has exactly k neighbors in each top-k set and the
two sets are disjoint. The signed Topographic Product is exactly zero for
**every** cutoff from 1 through N − 1 on this same input.

The disjointness claim applies through k. At cutoff N − 1 both neighbor sets
necessarily contain every other observation.

## Geometry

Let m = k + 1, use indices 0 ≤ i, j < m and set u(i) = m²i + i² and s = m³.
The observation with ID (i, j) has coordinates

```text
X(i, j) = (u(i), s u(j))
Y(i, j) = (s u(i), u(j)).
```

[Grid.lean](Grid.lean) proves that no distinct pair of axis locations has
another axis location as its midpoint. Thus all distances from any one
axis location are distinct. All horizontal squared gaps in X are less than
s². Two unequal vertical squared gaps before stretching differ by at least
one because they are integers. After stretching, their difference exceeds
every possible horizontal contribution. This gives strict distance orders
in X and, by transposition, in Y.

[Rank.lean](Rank.lean) counts strictly closer observations, including the
anchor at rank zero. Each rank occurs exactly once. In X, all k other
points sharing j come before any point with a different j. In Y, the
k nearest instead share i. Only the anchor shares both indices, and its
rank excludes it from both sets.

## Why the score vanishes

[Score.lean](Score.lean) uses Euclidean lengths and the running prefix
average of log ratios. At rank r let a and b be the neighbors in X and Y.
Writing distances from anchor p as Xₚ and Yₚ, the ratio is

```text
Q(p, r) = (Xₚ(b) / Xₚ(a)) × (Yₚ(b) / Yₚ(a)).
```

Transposing every ID via (i, j) ↦ (j, i) exchanges the two spaces up to a
coordinate swap. It exchanges the two ranked neighbors as well. The ratio
at the transposed anchor is the reciprocal of Q(p, r). The proof checks
that all selected lengths are positive. Each pair of logarithms sums to
zero. Fixed points of the transpose have ratio one. Cancellation holds
rank by rank, so it survives all prefix averages and every cutoff.

## Reproduce

Run `python -m verification.lean_topo` from the repository root.
The command rebuilds the proof, [audits its dependencies](Audit.lean)
and checks both development NumPy paths. [Check.lean](Check.lean) uses
integer squared distances to check the coordinates, all ties, top-k
overlap and reciprocal products. Python independently checks Q² with
fractions. The [evidence](evidence.json) records how many of the first
N × k ratios differ from one.

The six finite cases use m = 2, 4 and 21. For each size they include the
proved construction and a more compact example with s = m. The latter
examples are checked individually. The universal construction uses s = m³.
At m = 21, both layouts have 8,372 nonzero log terms among the first
8,820 rank comparisons, yet their signed sums vanish. Numerical tests
also exercise the default cutoff and all 15 cutoffs on a 16-point grid.
