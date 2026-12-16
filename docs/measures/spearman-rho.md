# Spearman Rank Correlation

Spearman correlation measures whether short and long distances keep their relative
order after projection.

`spearman_rho` is signed and ranges from −1 to 1. A perfect positive value means identical distance ranks. The lengths can change nonlinearly. All point pairs participate, so a high score can coexist with poor nearest-neighbor preservation.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "srho"}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

Rank each full vector separately from smallest to largest. Equal distances receive
their average rank. For example, two distances occupying positions 3 and 4 both
receive rank 3.5. Zero distances between different rows remain in the ranking.

Apply [Pearson correlation](pearson-r.md) to the two rank vectors. This uses one
global ranking per space. The per-anchor lists used in
[T&C](trustworthiness-continuity.md) answer a different question. At least three
rows and nonconstant distances in both spaces are required.

## Verification

For each distance the verifier counts strictly smaller and equal entries to obtain
a midrank, then computes centered products. It includes repeated distances and
distinct rows at zero distance.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/srho.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/spearman_rho.py)

## References

- [C. Spearman (1904). The Proof and Measurement of Association between Two Things](https://doi.org/10.2307/1412159). Pages 77–81, correlation of ranks.
- [C. Spearman (July 1906). ‘Footrule’ for Measuring Correlation](https://doi.org/10.1111/j.2044-8295.1906.tb00174.x). Section 5, squared rank differences.
- [Olivier Y. de Vel, Sofianto Li, Danny Coomans (1995). Non-Linear Dimensionality Reduction: A Comparative Performance Analysis](https://proceedings.mlr.press/r0/vel95a.html). Section 3.2, equation (7), distance ranks.
- [SAS Publishing. Corrections Involving the Spearman Correlation Coefficient: Sections 7.1.2 and 7.1.6](https://support.sas.com/publishing/bbu/companion_site/update/57255.pdf#page=1). Section 7.1.2, p. 1, ties.
