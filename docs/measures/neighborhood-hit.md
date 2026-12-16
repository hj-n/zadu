# Neighborhood Hit

Neighborhood Hit asks how often a point in the projection has the same class as a
nearby point.

`neighborhood_hit` is a fraction between 0 and 1. Higher values mean stronger local class agreement. A large majority class can give a high score even when the layout carries little class information. Compare layouts with the same labels and neighborhood size.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "nh", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Use an integer `1 <= k < n`. The default is `k=20`. Each row excludes itself. Equal distances are ordered by row index. Supply one label per row. The score uses only the projection and labels. The runner also takes the original array.

Set `return_local=True` on the runner for `local_neighborhood_hit`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

Let Yᵢ be the projected neighbors of row i and ℓᵢ its label. Count the rows j in
Yᵢ with ℓⱼ = ℓᵢ and divide by k. Average the resulting fractions over all n rows,
giving each observation equal weight.

The original distances play no role. For a preservation question, use
[Trustworthiness and Continuity](trustworthiness-continuity.md) alongside this
score.

## Verification

The reference counts matching labels in independently sorted neighbor lists. The
checks include coincident rows, partial agreement and the full list of other
observations.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/nh.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/neighborhood_hit.py)

## References

- [F.V. Paulovich, L.G. Nonato, R. Minghim, H. Levkowitz (2008). Least Square Projection: A Fast High-Precision Multidimensional Projection Technique and Its Application to Document Mapping](https://doi.org/10.1109/TVCG.2007.70443). Section 4.2, Figures 10 and 12.
- [Mateus Espadoto, Rafael M. Martins, Andreas Kerren, Nina S. T. Hirata, Alexandru C. Telea (2021). Toward a Quantitative Survey of Dimension Reduction Techniques](https://doi.org/10.1109/TVCG.2019.2944182). Section 6.2 and Table 5.
