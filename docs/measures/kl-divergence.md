# Kullback–Leibler Divergence

Compare the relative concentration of observations in the input and the
projection. Each probability belongs to a row, so no common coordinate grid is
needed.

`kl_divergence` uses forward KL in natural log units. Lower is better, with zero for equal mass vectors. It can be large if a row with high original mass receives very little projected mass. Reversing the spaces can change the result.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "kl_div", "params": {"sigma": 0.1}}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

For each space, let D be the largest pair distance. At row i sum exp(−(dᵢⱼ / D)² /
σ) over all j, including the row itself. Divide these sums by their total across
rows. The resulting vectors p and q assign a share of the total mass to each
original and projected observation, respectively.

Use a positive `sigma`, default 0.1. Smaller values emphasize shorter distances. Each space needs a positive diameter. Resizing either layout uniformly preserves the mass vectors. Keep the same bandwidth and row correspondence across comparisons.

Compute ∑ᵢ pᵢ log(pᵢ / qᵢ). Each self term contributes one to its row’s kernel
sum, so every mass is positive. Two different shapes can have the same relative
densities. Use [Distance-to-Measure](distance-to-measure.md) for a symmetric
comparison of the same shares.

## Verification

The reference builds Gaussian sums from scalar distances, includes every diagonal
term and computes the forward divergence. The fixtures cover multiple bandwidths,
repeated locations and a uniform rescaling.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/kl_div.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/kl_divergence.py)

## References

- [S. Kullback, R. A. Leibler (1951). On Information and Sufficiency](https://doi.org/10.1214/aoms/1177729694). Equation (2.4), relative information.
- [Moor et al., Topological Autoencoders, version 1](https://arxiv.org/pdf/1906.00722v1#page=7). Section 5.2, Definition 1, equations (10)–(11).
- [Michael Moor, Max Horn, Bastian Rieck, Karsten Borgwardt (2020). Topological Autoencoders](https://proceedings.mlr.press/v119/moor20a.html). Section 5.1.3, p. 6.
- [Moor et al., Topological Autoencoders, evaluation code](https://github.com/BorgwardtLab/topological-autoencoders/blob/db4069a62693320ff22de3373aed8b28543f50a0/src/evaluation/measures_optimized.py#L209-L236). Kernel and probability vectors.
