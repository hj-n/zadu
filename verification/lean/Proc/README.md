# Zero matched Procrustes and zero Topographic Product on the same grid

[Proc.joint](Witness.lean) proves that for every k ≥ 2, two aligned planar
configurations of (k + 1)² points satisfy all of the following.

- Distances from each anchor have no ties in either space.
- Each anchor has two disjoint sets of k nearest neighbors.
- Reusing the original neighbor IDs gives a positive denominator and
  exactly zero Procrustes residual at **every** anchor. The mean is zero.
- On the same coordinates the signed Topographic Product is zero at
  every cutoff from 1 to (k + 1)² − 1.

The zero Procrustes result concerns the matched-ID reference for 2.0.
Version 0.5.4 pairs two independently ranked lists. Its scores appear
separately in the [numerical report](../../results/proc.json).

## Construction

Set m = k + 1, s = m³ and u(i) = m²i + i² for 0 ≤ i < m. Each observation
has a fixed ID (i, j). The original and projected coordinates are

```text
X(i, j) = (u(i), s u(j))
Y(i, j) = (u(i),   u(j) / s).
```

Only the vertical coordinate changes, by a factor of 1/s². The k nearest
neighbors in X share j. The k nearest neighbors in Y share i. Only the
anchor shares both indices, and both lists exclude it.

## Why the two scores vanish

[Fit.lean](Fit.lean) defines the centered squared residual over all real
2 × 2 matrices with orthonormal columns, including reflections. Each
original neighborhood contains at least two distinct points, so its
centered sum of squares is positive. Within that neighborhood, the
change in the vertical coordinate is a constant translation. Subtracting
the two centroids removes it. The identity matrix attains zero and every
orthogonal fit has nonnegative residual. This argument also covers
collinear neighborhoods and needs no uniqueness assumption on the fit.

[Scale.lean](Scale.lean) relates these coordinates to the
[Topographic Product grid](../Topo/README.md). Its projected points have
all been divided by s. This positive uniform rescaling preserves their
distance order and cancels in every distance ratio. The original proof
of rankwise cancellation therefore applies at every cutoff. The neighbor
disjointness and Procrustes statements use the specified k.

## Finite comparisons

Run `python -m verification.lean_proc` from the repository root.
It builds the proof, [audits the declarations](Audit.lean) and replays
[exact calculations](Check.lean) for k = 2, 4 and 20. The [evidence](evidence.json)
records the axis coordinates, divisor, smallest denominator and both
Procrustes scores. The matched residual follows from the unchanged
centered coordinates. In 0.5.4 the independently selected lists lie on
perpendicular lines. The best fit aligns the lines with one of two
orientations. Lean evaluates the absolute cross term using rational
arithmetic. Python sorts all distances and checks both signs directly.

The command compares both released NumPy paths with the rank-paired
targets, checks the matched reference and evaluates Topographic Product
on the compressed coordinates. Run `python -m pytest -q verification/test_proc.py`
to check the default k, the direct fit with identical neighbor lists and
all 24 Topographic Product cutoffs on a 25-point example. The exact
theorem concerns real arithmetic. These tests cover selected floating-point
executions of the implementations.
