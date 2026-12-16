# Distance-to-Measure

Use this score to measure how much density mass is redistributed among
observations after projection.

`distance_to_measure` returns the L1 distance between the original and projected sample-mass vectors. It is symmetric and lies between 0 and 2. Lower is better. Dividing by two gives the total variation distance between these vectors.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "dtm", "params": {"sigma": 0.1}}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

For each space, let D be the largest pair distance. At row i sum exp(−(dᵢⱼ / D)² /
σ) over all j, including the row itself. Divide these sums by their total across
rows. The resulting vectors p and q assign a share of the total mass to each
original and projected observation, respectively.

Use a positive `sigma`, default 0.1. Smaller values emphasize shorter distances. Each space needs a positive diameter. Resizing either layout uniformly preserves the mass vectors. Keep the same bandwidth and row correspondence across comparisons.

Compute ∑ᵢ |pᵢ − qᵢ|. An increase at one row is balanced by decreases elsewhere.
Taking absolute values preserves both contributions. A score of zero establishes
agreement of density shares. Use [Stress](stress.md) to evaluate the pair lengths
themselves.

## Verification

The reference constructs probabilities independently from pair distances and sums
absolute changes. It exercises duplicate rows and changes of scale and bandwidth.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/dtm.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/distance_to_measure.py)

## References

- [Michael Moor, Max Horn, Bastian Rieck, Karsten Borgwardt (2020). Topological Autoencoders](https://proceedings.mlr.press/v119/moor20a.html). Section 5.1.3, density evaluation.
- [Moor et al., Topological Autoencoders, evaluation code](https://github.com/BorgwardtLab/topological-autoencoders/blob/db4069a62693320ff22de3373aed8b28543f50a0/src/evaluation/measures_optimized.py#L209-L236). Sample masses and L1 comparison.
- [Hyeon Jeon, Hyung-Kwon Ko, Soohyun Lee, Jaemin Jo, Jinwook Seo (2022). Uniform Manifold Approximation with Two-phase Optimization](https://doi.org/10.1109/VIS54862.2022.00025). Section 4.1, distribution measures.
