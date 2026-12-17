# Procrustes

Procrustes measures how closely a projected neighborhood can be aligned with the
corresponding local configuration in the input space.

`procrustes` is a nonnegative residual. Lower is better. Translation, rotation and reflection can be absorbed by the fit. Changing the scale of the projection can change the score. Every original neighborhood must have positive variance.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "proc", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Use an integer `2 <= k < n`. The default is `k=20`. Each row excludes itself. Equal distances are ordered by row index.

## Definition

For each anchor in ZADU 0.5.4, collect the k closest original rows and the k
closest projected rows in distance order. Pair the two lists by position. Subtract
each list’s own centroid to obtain matrices A and B.

Write AᵀB = UΣVᵀ for the thin singular value decomposition and R = UVᵀ. The row residual is ‖A − BRᵀ‖²<sub>F</sub> / ‖A‖²<sub>F</sub>. Average these residuals across anchors. The fit has no free scale factor.

## Can a perfect fit hide lost neighbors?

Yes, when the fit compares the same original neighbor IDs in both spaces.
This is the convention in the 2.0 reference calculation. Imagine a grid
where the nearest neighbors lie along rows. Compress the vertical axis
until the nearest neighbors lie along columns. Each original row moves
by a single translation, so centering removes its entire displacement.

On a 21 × 21 grid with k = 20, all 8,820 directed neighbor relationships
change. The matched residual is exactly zero at every point. The signed
[Topographic Product](topographic-product.md) is also zero at every cutoff
on these coordinates. If neighbor identity matters, compare the two sets
of neighbor IDs as well.

| Calculation on this grid | Score |
| --- | ---: |
| Procrustes using the original IDs in both spaces, 2.0 reference | 0 |
| Procrustes pairing by rank, 0.5.4 | ≈ 0.99986 |
| Topographic Product | 0 |

The second fit compares a horizontal row with a compressed vertical
column. An orthogonal transformation can rotate the column but cannot
restore its scale. The Lean proof covers the matched fit for every k ≥ 2
on a grid of side k + 1, with no distance ties.

## Verification

The independent calculation uses the sum of singular values to obtain the minimum
residual without constructing the rotation. The tested input dimension is at least
the projected dimension. Three grids with 9, 25 and 441 observations
also have exact rational targets for both pairing conventions.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/proc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/procrustes.py)

## References

- [Yair Goldberg, Ya’acov Ritov (2009). Local procrustes for manifold embedding: a measure of embedding quality and embedding algorithms](https://doi.org/10.1007/s10994-009-5107-9). Section 3, equations (1), (3) and (4), local orthogonal fit.
