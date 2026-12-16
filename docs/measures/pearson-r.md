# Pearson Correlation

Pearson correlation measures the linear association between original and projected
pair lengths.

`pearson_r` ranges from −1 to 1. A value near 1 indicates strong positive linear association. A value near zero indicates little linear association. The sign matters. A perfect positive correlation allows a shift and a positive rescaling of the distance vector.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "pr"}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

Center both vectors by subtracting their respective means to obtain a and b.
Compute r = (a · b) / (‖a‖₂ ‖b‖₂). At least three rows and nonconstant pair
distances in each space are required. Equal locations in distinct rows contribute
their zero distance.

Use [normalized Stress](stress.md) when the size of the distance errors matters.
Use [Spearman correlation](spearman-rho.md) for monotone association.

## Can every nearest neighbor change?

Yes. Even a correlation arbitrarily close to 1 can coexist with zero
nearest-neighbor overlap. Take six points on a line with L > 5. Each
column tracks the same observation before and after projection.

| Row ID | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input | 0 | 1 | 3 | L | L + 1 | L + 3 |
| Projection | 0 | 3 | 1 | L | L + 3 | L + 1 |
| Nearest row in the input | 1 | 0 | 1 | 4 | 3 | 4 |
| Nearest row in the projection | 2 | 2 | 0 | 5 | 5 | 3 |

Every nearest neighbor is unique. The two triples move farther apart
as L increases, while the changes within each triple stay the same.
For these 15 pairs, the correlation is exactly

```text
r = 1 − 80 / (9(L − 2)² + 80).
```

| L | Pearson correlation | Rows retaining their nearest neighbor |
| ---: | ---: | ---: |
| 10 | 0.878049 | 0/6 |
| 100 | 0.999075 | 0/6 |
| 1000 | 0.999991 | 0/6 |

For any ε > 0, every L > max(5, 80/ε) gives 1 − ε < r < 1.
When local relationships matter, check neighbor identities directly
alongside the correlation.

## Verification

The [Lean proof](https://github.com/hj-n/zadu/tree/codex/tnc-verification/verification/lean/PR)
derives the formula from the six coordinates and checks the unique
nearest neighbor of every row. The three examples above also run through
both released NumPy entry points.

The reference computes centered products of explicit pair lists. It includes
coincident rows, uniform scaling and layouts with reordered pairs.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/pr.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/pearson_r.py)

## References

- [Karl Pearson (1896). VII. Mathematical contributions to the theory of evolution.—III. Regression, heredity, and panmixia](https://doi.org/10.1098/rsta.1896.0007). Section 4(b), pp. 264–265, product moments.
- [Xin Geng, De-Chuan Zhan, Zhi-Hua Zhou (2005). Supervised Nonlinear Dimensionality Reduction for Visualization and Classification](https://doi.org/10.1109/TSMCB.2005.850151). Section IV.A.1, equation (3), distance vectors.
