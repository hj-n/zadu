# Distance-to-Measure

Use this score to measure how much density mass is redistributed among
observations after projection.

`distance_to_measure` returns the L1 distance between the original and projected sample-mass vectors. It is symmetric and lies in [0, 2) in exact arithmetic. Lower is better. Dividing by two gives the total variation distance between these vectors.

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

## How bandwidth limits the score

The 2.0 design calls the released density L1 calculation `topoae`.
For n observations and bandwidth σ > 0, each kernel sum lies between
L and n. The self-term contributes one to the lower bound.

```text
L = 1 + (n − 1) exp(−1/σ)
0 ≤ TopoAE score ≤ 2(n − L)/(n + L) < 2
```

For n = 100 the upper bound is about 1.960 at σ = 0.1 and 0.099 at
σ = 10. Large bandwidths limit how much the mass vectors can differ.
Compare projections at the same bandwidth. The formula gives an upper
bound without claiming that every dataset can attain it.

## Chazal comparison in the 2.0 design

The reference-only `chazal` method uses a mass fraction m with
1/n < m < 1. For each observation, sort the distances to all observations
in its own space, including itself and duplicates. Divide distances by
that space's diameter and square them. Take the first ⌊nm⌋ values in full
and weight the next by the fractional part of nm. Divide the weighted
sum by nm and take its square root.

Chazal et al. define a pointwise distance. ZADU compares the two spaces
by averaging the absolute differences of the diameter-scaled pointwise
values. The first unit of weight falls on a zero distance, so

```text
0 ≤ Chazal comparison ≤ √(1 − 1/(nm)).
```

The released API accepts `sigma`. The `method` and `mass` parameters
belong to the 2.0 reference.

## When the two scores disagree

Project the four vertices of a regular tetrahedron onto two locations.

| Row | Original coordinates | Projected coordinate |
| ---: | --- | ---: |
| 0 | (1, 1, 1) | 0 |
| 1 | (1, −1, −1) | 0 |
| 2 | (−1, 1, −1) | 1 |
| 3 | (−1, −1, 1) | 1 |

Every row has the same density share of 1/4 in each space, so the
TopoAE score is **zero for every positive bandwidth**. The first two
normalized distances are (0, 1) in the original and (0, 0) in the
projection. At m = 1/2, the Chazal comparison reaches its **maximum
of 1/√2**. The same coordinates attain the corresponding upper bound
for every 1/4 < m ≤ 1/2.

## Verification

Lean proves both bounds and checks the four-point example from its
coordinates. Run `python -m verification.lean_dtm` to audit the proofs,
compare exact inputs to the exponential and square root, and check the
numerical scores against rational intervals. Only the density L1 score
is evaluated through the released API.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/dtm.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/distance_to_measure.py)

## References

- [Michael Moor, Max Horn, Bastian Rieck, Karsten Borgwardt (2020). Topological Autoencoders](https://proceedings.mlr.press/v119/moor20a.html). Section 5.1.3, density evaluation.
- [Moor et al., Topological Autoencoders, evaluation code](https://github.com/BorgwardtLab/topological-autoencoders/blob/db4069a62693320ff22de3373aed8b28543f50a0/src/evaluation/measures_optimized.py#L209-L236). Sample masses and L1 comparison.
- [Hyeon Jeon, Hyung-Kwon Ko, Soohyun Lee, Jaemin Jo, Jinwook Seo (2022). Uniform Manifold Approximation with Two-phase Optimization](https://doi.org/10.1109/VIS54862.2022.00025). Section 4.1, distribution measures.
- [Frédéric Chazal, David Cohen-Steiner, Quentin Mérigot (2011). Geometric Inference for Probability Measures](https://doi.org/10.1007/s10208-011-9098-0). Definition 3.2, p. 739, pointwise distance in the 2.0 reference.
