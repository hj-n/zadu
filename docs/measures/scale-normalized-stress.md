# Scale-Normalized Stress

Compare distance patterns when the projection can be resized freely. The score
fits one scale for the entire layout.

`scale_normalized_stress` has minimum 0 and maximum √(1 − 1/(n − 1)²) for n observations. Lower is better. Zero means all projected pair lengths are proportional to the original lengths. A single scale cannot undo an uneven stretch along one axis.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "sn_stress"}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

Choose a > 0 to minimize ‖u − av‖₂. Expanding the quadratic gives the optimum a =
(u · v) / (v · v). Report ‖u − av‖₂ / ‖u‖₂. The scale multiplies the projected
distances.

Both spaces must have positive distance energy and the distance dot product
must be positive. Coincident rows still contribute a pair. A collapsed
projection has no fitted score. There are no tuning parameters.

## What the fit removes

For input positions (0, 1, 2), doubling every position gives
[normalized Stress](stress.md) of 1. The fitted scale is 1/2, so
Scale-Normalized Stress is zero. Moving only the last position to 3
instead gives distance vectors (1, 2, 1) and (1, 3, 2). The best scale
is 9/14 and the score is 1/√28, about 0.189.

## Numerical evaluation

The development version uses two passes in NumPy. The first fits one
scale across all blocks. The second measures the residual lengths using
that same fit. Separate powers of two keep the distance units manageable
even when the physical scale exceeds the range of a floating-point number.
Direct evaluation of the residual preserves small errors near a perfect fit.

The standalone function accepts a pair of distance matrices or cached
pair statistics. Matrices must be finite, symmetric and nonnegative,
with zero diagonals and at least one pair positive in both spaces.
The function checks these conditions but does not check every triangle
inequality. Older caches containing only rounded sums can lose precision
near zero. Use coordinates when small residuals matter.

## Why the maximum is below one

The squared score is 1 − (u · v)²/(‖u‖² ‖v‖²). The triangle inequality
forces the cosine between the two nonzero distance vectors to be at
least 1/(n − 1). The [one-dimensional example](stress.md#bounds-at-a-fixed-sample-count)
attains this limit. Each space has n − 1 unit distances and just one
pair has unit distance in both. All other distances are zero.

## Verification

The independent reference fits the physical scale with 96-digit decimal
arithmetic on explicit pair lengths. The 18 inputs include extreme changes
of units and a nearly proportional projection. Nine shared inputs also
have exact squared scores checked by Lean.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/sn_stress.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/541bb3779cc8de381f85bec6dee1227c1dee8e81/src/zadu/measures/scale_normalized_stress.py)

## References

- [Kiran Smelser, Jacob Miller, Stephen Kobourov (2024). “Normalized Stress” is Not Normalized: How to Interpret Stress Correctly](https://doi.org/10.1109/BELIV64461.2024.00010). BELIV 2024, scale optimization.
- [Smelser, Miller and Kobourov, BELIV manuscript, version 2](https://arxiv.org/pdf/2408.07724v2#page=5). Section 3.2.3, equation (4), p. 6.
