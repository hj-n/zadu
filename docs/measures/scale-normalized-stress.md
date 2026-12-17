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

Choose a ≥ 0 to minimize ‖u − av‖₂. Expanding the quadratic gives the optimum a =
(u · v) / (v · v). Report ‖u − av‖₂ / ‖u‖₂. The scale multiplies the projected
distances.

Both spaces must have a positive distance. Compare with [normalized
Stress](stress.md) to see how much of the distance error a uniform change in scale
can remove.

## Why the maximum is below one

The squared score is 1 − (u · v)²/(‖u‖² ‖v‖²). The triangle inequality
forces the cosine between the two nonzero distance vectors to be at
least 1/(n − 1). The [one-dimensional example](stress.md#bounds-at-a-fixed-sample-count)
attains this limit. Each space has n − 1 unit distances and just one
pair has unit distance in both. All other distances are zero.

## Verification

The verifier fits the scale from explicit dot products, then evaluates the
residual vector. A scaled copy supplies a zero target.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/sn_stress.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/scale_normalized_stress.py)

## References

- [Kiran Smelser, Jacob Miller, Stephen Kobourov (2024). “Normalized Stress” is Not Normalized: How to Interpret Stress Correctly](https://doi.org/10.1109/BELIV64461.2024.00010). BELIV 2024, scale optimization.
- [Smelser, Miller and Kobourov, BELIV manuscript, version 2](https://arxiv.org/pdf/2408.07724v2#page=5). Section 3.2.3, equation (4), p. 6.
