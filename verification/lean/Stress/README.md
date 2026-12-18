# Sharp finite-sample bounds for three Stress scores

[Stress.sharp](Sharp.lean) is one theorem shared by three scores. Fix n ≥ 2
aligned observations with at least one positive distance in each space.
The two distance matrices can be arbitrary pseudometrics. Distinct rows
may occupy the same location. The examples attaining the bounds use
ordinary Euclidean distances on a line.

| Score | Minimum | Maximum at fixed n |
| --- | ---: | ---: |
| Normalized Stress | 0 | Unbounded |
| Scale-Normalized Stress | 0 | √(1 − 1/(n − 1)²) |
| Non-Metric Stress | 0 | √(1 − 2/n) |

The two finite maxima are strictly below 1. Both are zero when n = 2.
The Non-Metric Stress result uses a single fitted value for each distinct
original distance. The primary-tie alternative is outside this proof.

## Notation

Write u and v for vectors of original and projected distances over
unordered pairs of different rows. Let M = n(n − 1)/2. Below, L(u) is
the sum of entries, E(u) the sum of squares and C the dot product u · v.
Lean sums over both directions, doubling all three quantities and leaving
the scores unchanged. The diagonal is omitted from the isotonic objective
because a fitted function can have f(0) > 0. Pairs of different rows at
distance zero remain in the objective.

## Scale-Normalized Stress

The [score identity](Bounds.lean) obtained by substituting the fitted
scale C/E(v) gives SN² = 1 − C²/(E(u)E(v)). Nonnegative vectors alone
can have disjoint support. The triangle inequality rules that out for
two nonzero distance vectors and gives the stronger inequality

```text
E(u) E(v) ≤ (n − 1)² C².
```

For positive energies this implies C > 0, so C/E(v) is admissible
when the fitted scale must be strictly positive. The NumPy implementation
evaluates the residual directly. The squared identity is useful for the
proof but can lose small residuals in floating-point arithmetic.

[Cut.lean](Cut.lean) first splits the observations into any two nonempty
sets A and B. Let W be the sum of v across this split. Routing each
within-A pair through one fixed point in B bounds the within-A sum by
(|A| − 1) W. The same argument for B gives L(v) ≤ (n − 1) W.

[Angle.lean](Angle.lean) applies this inequality to successive levels
of the function f(i) = u(a,i). Each step subtracts the smallest positive
value from all positive entries. The support strictly shrinks. The sum
of the level widths across which i and j are separated is |f(i) − f(j)|,
at most u(i,j). Since f(a) = 0, the result for any b is

```text
u(a,b) L(v) ≤ (n − 1) C.
```

Multiply by u(a,b) and sum over pairs. Repeat with the spaces exchanged.
Multiplying the two inequalities and cancelling the positive sums L(u)
and L(v) proves the stated bound.

## Non-Metric Stress

For a pair at projected distance d, the other n − 2 rows each contribute
at least d to the sum of their distances to its two endpoints. Including
the pair itself gives L(v) ≥ (n − 1)d. Multiplying by d and summing yields
L(v)² ≥ (n − 1) E(v), as proved in [Moments.lean](Moments.lean).

A constant fit at the mean L(v)/M is nondecreasing. The best
nondecreasing fit therefore has squared normalized error at most

```text
1 − L(v)²/(M E(v)) ≤ 1 − 2/n.
```

[Bounds.lean](Bounds.lean) uses the infimum of squared losses over all
nondecreasing real functions. [Sharp.lean](Sharp.lean) explicitly proves
attainment on the extremal input. The theorem concerns the optimal score
and does not verify a particular isotonic regression algorithm.
A function has one value at each input, so this is the secondary policy.
The primary policy allows different fitted lengths within a tie and
is covered by the numerical comparisons only.

## Attaining the bounds

[Line.lean](Line.lean) places row a at 1 and all other rows at 0. Put
a different row b at 1 in the projection and all remaining rows at 0.
Each space has n − 1 unit distances. Only the pair {a,b} has distance
one in both, so C = 1 and SN reaches its upper bound.

For n > 2, the mean projected distance is 2/(n − 1) in the group with
original distance zero and 1/(n − 1) in the group with original distance
one. The two means are decreasing. The optimal monotone fit pools them
at 2/n. The proof writes the excess error over this constant fit as two
nonnegative squares with nonnegative coefficients plus a nonnegative
multiple of f(1) − f(0). This also covers n = 2, where only one group
is occupied. NM reaches its upper bound on the same pair of inputs.

Identical spaces give three zeros. To attain any ordinary Stress t ≥ 0,
keep the same isolated row and change its coordinate from 1 to 1 + t.
This construction works for every fixed n.

## Reproduce

Run `python -m verification.lean_stress` from the repository root.
It checks [axiom dependencies](Audit.lean), evaluates nine exact
[unordered-pair calculations](Check.lean) and compares all three scores
through both NumPy paths. The [evidence](evidence.json) stores
squared scores as fractions. The comparison tests the tolerance in
rooted score units by squaring the endpoints of the allowed interval.

Run `python -m pytest -q verification/test_stress.py` to check the shared
maximizer at every sample count from 2 through 100. The proof covers all
finite n in its domain. The numerical checks cover selected executions.
