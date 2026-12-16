# Normalized Stress

Use normalized Stress when a distance in the projection should represent the same
length in the original data. Both scale and shape affect this score.

`stress` is nonnegative, with zero for identical pair lengths. If the projection doubles every distance, the score is 1. Scores can exceed 1. Use [Scale-Normalized Stress](scale-normalized-stress.md) when display scale is arbitrary.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "stress"}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

The score is ‖u − v‖₂ / ‖u‖₂. Equivalently, divide the sum of squared length
errors by the sum of squared original lengths and take the square root. A common
change of units in both spaces leaves the result unchanged.

At least two rows and a positive original distance are required. If the projection
collapses all rows to one location, the numerator equals the denominator and the
score is 1.

## Verification

The reference enumerates pairs explicitly and sums squared residuals. The inputs
include a change of units, a collapsed projection and a change of geometry.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/stress.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/stress.py)

## References

- [Kiran Smelser, Jacob Miller, Stephen Kobourov (2024). “Normalized Stress” is Not Normalized: How to Interpret Stress Correctly](https://doi.org/10.1109/BELIV64461.2024.00010). BELIV 2024, normalized Stress.
- [Smelser, Miller and Kobourov, BELIV manuscript, version 2](https://arxiv.org/pdf/2408.07724v2#page=5). Equation (2), pp. 5–6.
