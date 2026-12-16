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

## How density KL relates to DTM

Let T be the TopoAE DTM score for the same n rows and the same σ.
Both scores use exactly the same probability vectors. With natural logs,

```text
L = 1 + (n − 1) exp(−1/σ)
T²/2 ≤ KL(p ‖ q) ≤ T log(n/L).
```

The scores reach zero together, but they can prefer different projections.
For input (0, 1, 2, 3, 4) and σ = 0.1, the smaller value in each column
indicates the preferred projection.

| Projected coordinates | TopoAE DTM | Density KL |
| --- | ---: | ---: |
| (0, 1, 2, 3, 12) | **0.195946** | 0.058645 |
| (0, 1, 3, 7, 11) | 0.221404 | **0.033211** |

Lean proves the bounds. A separate interval calculation verifies the two
strict orderings before rounding.

## Which perplexities are possible?

The next two results concern the SNE and t-SNE reference definitions for
2.0. The released `kl_div` API computes density KL only.

Exclude the anchor from each input row. Let rᵢ count the neighbors tied
at the smallest distance in row i. Allowing limiting distributions, a
single perplexity k can be used for all rows exactly when

```text
maxᵢ rᵢ ≤ k ≤ n − 1.
```

For example, each corner of a square has two nearest neighbors. The range
is [2, 3]. At 2, only the two closest neighbors share the mass. At 3, all
three neighbors have equal mass. Every value strictly between 2 and 3
has a unique finite positive Gaussian bandwidth per row. The endpoints
are limits for a nonconstant row. If every distance in a row is equal,
every positive bandwidth gives n − 1.

## Can a scale search assume one minimum?

No. In the t-SNE reference objective, rescaling the projected coordinates
changes the Student probabilities. For three input pairs in six dimensions
and projected coordinates (0, 11, 13, 14, 16, 17), the common input
perplexity is about 1.241528. Five scales give the following values.

| Scale | t-SNE KL in nats |
| ---: | ---: |
| 0.04 | 1.357612 |
| 0.08 | 1.335219 |
| 0.40 | 1.421281 |
| 0.80 | 1.415979 |
| 1.00 | 1.417649 |

The value at 0.08 lies below both endpoints of [0.04, 0.4]. The same
holds at 0.8 for [0.4, 1]. Continuity forces a local minimum inside each
interval. The [Lean proof](https://github.com/hj-n/zadu/blob/codex/tnc-verification/verification/lean/KL/README.md)
uses exact comparisons and gives the input coordinates. The sampled
scales illustrate the inequalities and need not be the minimizers.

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
- [Hinton and Roweis (2002). Stochastic Neighbor Embedding](https://papers.nips.cc/paper_files/paper/2002/hash/6150ccc6069bea6b5716254057a194ef-Abstract.html). Section 2, equations (1)–(4).
- [Van der Maaten and Hinton (2008). Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html). Sections 2–3.
