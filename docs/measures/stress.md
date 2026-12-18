# Normalized Stress

Use normalized Stress when a distance in the projection should represent the same
length in the original data. Both scale and shape affect this score.

`stress` is nonnegative, with zero for identical pair lengths. If the projection doubles every distance, the score is 1. There is no finite upper bound, even for a fixed number of observations. Use [Scale-Normalized Stress](scale-normalized-stress.md) when display scale is arbitrary.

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

## Which changes of units preserve the score?

For input coordinates (0, 1, 2) and projection (0, 1, 3), the three
pair lengths are (1, 2, 1) and (1, 3, 2). The squared errors sum to 2
and the squared input lengths sum to 6. The result is √(1/3).
Multiplying both sets of coordinates by the same positive factor
leaves this ratio unchanged.

If only the projection changes, scale matters. When every projected
length is c times its input length, the score is |1 − c|. Tripling the
lengths gives 2, which exceeds the score of a collapsed projection.
For comparisons across projections, use consistent distance units or
choose [Scale-Normalized Stress](scale-normalized-stress.md) if a
uniform change of display scale should have no cost.

## Numerical behavior in development

`stress` returns one global value and has no tuning parameters. The
NumPy implementation can rescale coordinates by powers of two before
computing distances. It restores common units before subtracting each
pair of lengths. The sums of squares track their own scales, which
keeps small residuals from vanishing during squaring. For example,
lengths of 10¹⁵⁴ and 5 × 10¹⁵³ give a score of 0.5.

The standalone function accepts either precomputed pair statistics or
two finite, nonnegative, symmetric `n × n` distance matrices with zero
diagonals. Supplied distances determine the score. ZADU raises
`ValueError` for a collapsed input or a result above the finite
float64 range. At large scores, the spacing between successive
float64 values can exceed a fixed absolute tolerance.

## Bounds at a fixed sample count

For n ≥ 2 observations, each score has minimum zero. The two fitted
scores require at least one positive pair distance in each space.

| Measure | Maximum | At n = 5 | At n = 10 |
| --- | ---: | ---: | ---: |
| Normalized Stress | Unbounded | Unbounded | Unbounded |
| [Scale-Normalized Stress](scale-normalized-stress.md) | √(1 − 1/(n − 1)²) | 0.9682 | 0.9938 |
| [Non-Metric Stress](non-metric-stress.md), secondary ties | √(1 − 2/n) | 0.7746 | 0.8944 |

Multiplying all original distances by 1 + t in the projection gives
ordinary Stress t for any t ≥ 0. The fitted scores stay at zero.

To attain both finite maxima at once, place one row at 1 and all others
at 0. In the projection, move the 1 to a different row. For example,
use (1, 0, 0, 0, 0) and (0, 1, 0, 0, 0). This construction allows
different observations to coincide. With only two observations, both
fitted scores are always zero on valid inputs.

## Verification

The independent reference enumerates pairs and computes the two norms
with `math.dist` and `math.hypot`. The 19 inputs include common changes
of units, a collapsed projection, duplicate rows and changes of geometry.
Nine of these inputs also have exact squared scores checked by Lean.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/stress.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/bd140c17a2fe04894fe571072019802c9d4c368d/src/zadu/measures/stress.py)

## References

- [Kiran Smelser, Jacob Miller, Stephen Kobourov (2024). “Normalized Stress” is Not Normalized: How to Interpret Stress Correctly](https://doi.org/10.1109/BELIV64461.2024.00010). BELIV 2024, normalized Stress.
- [Smelser, Miller and Kobourov, BELIV manuscript, version 2](https://arxiv.org/pdf/2408.07724v2#page=5). Equation (2), pp. 5–6.
