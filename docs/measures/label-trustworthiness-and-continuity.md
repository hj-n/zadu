# Label Trustworthiness and Continuity

Label T&C asks how much the separation of each pair of classes changes between the
data and the projection. It measures whether the projection preserves the original
degree of class separation.

`label_trustworthiness` falls when originally separated classes become mixed. `label_continuity` falls when classes appear more separated in the projection. Higher is better in both directions. With the default `cvm="dsc"` both scores lie in [0, 1].

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "l_tnc", "params": {"cvm": "dsc"}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Supply one label per row.

## Definition

Select each unordered pair of labels once. Keep only the rows from that pair in
both spaces and compute a class validation score in each. Let Δ be the original
score minus the projected score.

Trustworthiness is 1 − mean(max(Δ, 0)). Continuity is 1 − mean(max(−Δ, 0)). Both
means include every pair, with equal weight regardless of class size. At least two
labels are required.

### Choosing the class score

The default uses the pair’s [nearest-centroid success fraction](distance-consistency.md). With `cvm="ch_btw"`, ZADU 0.5.4 evaluates a transformed dispersion ratio with a baseline estimated from 20 shuffled labelings per pair and space. This option uses NumPy’s global random state. Record the seed, row order and evaluation order for reproducible comparisons. Use nonconstant radial distances within each evaluated pair.

### CH-A in the 2.0 design

The 2.0 design replaces the CH-btw option with `cvm="ch_a"`.
It uses [Jeon et al. (2025), §5.1](https://doi.org/10.1109/TPAMI.2025.3548011)
on each pair of labels, with the deterministic baseline of equation (13).
The reference uses the binary coefficient `4.432010535838295 / 2` in
equation (8), converted from the [calibrated implementation](https://github.com/hj-n/clm/blob/927927f8e3cd8874fef056d06defbee215a55173/measures/calinski_harabasz.py#L26-L132).
It is a reference-only calculation. For historical CH-btw results use
`cvm="ch_btw"` with 0.5.4. The standard [Calinski–Harabasz score](internal-validation-measure.md)
is a separate choice under `ivm`.

## Joint score bounds

With two classes, at least one of the two scores must equal 1. With
three classes, at least one must reach 2/3. These constraints follow
from the number of pairs that can contribute to each penalty.

Let K ≥ 2 be the number of observed classes and P = K(K − 1)/2.
If every pair score lies in [0, 1] in both spaces, then Label
Trustworthiness (LT) and Label Continuity (LC) satisfy

```text
0 ≤ LT ≤ 1               0 ≤ LC ≤ 1
LT + LC ≥ 1              max(LT, LC) ≥ ⌈P/2⌉ / P
```

Each pair contributes at most one unit of penalty and can affect only
one direction. The total penalty across both directions is at most P.
One direction therefore has at most ⌊P/2⌋ contributing pairs. When P
is odd, the larger score must be strictly above 1/2.

| Classes | Pairs | Lower bound on the larger score |
| ---: | ---: | ---: |
| 2 | 1 | 1 |
| 3 | 3 | 2/3 |
| 4 | 6 | 1/2 |
| 5 | 10 | 1/2 |
| 6 | 15 | 8/15 |

For a three-class example, take two points per class on a line.
Place A and B at (−1, 1) and C at (9, 11). In the projection,
exchange the positions of B and C. Under strict DSC, the pair A–B
gains one unit of separation and A–C loses one. B–C stays unchanged,
so LT and LC both equal 2/3. In 0.5.4 the first label wins centroid
ties. The same coordinates then give 5/6 in both directions.

A perfect pairwise result can coexist with a drop in overall DSC. In
[this six-point example](distance-consistency.md#what-pairwise-scores-miss),
each pair keeps its score of 1/2 while the all-class score falls to zero.

## Verification

Lean proves the joint bounds under the stated pair-score assumption.
Run `python -m verification.lean_l_tnc` to audit the proof and replay
the exact DSC cases. The proof leaves the individual validation measures
outside its scope.

The reference enumerates label pairs and reconstructs both directional means. It
checks the centroid option and a fixed sequence of shuffled labels for the
dispersion option. Each check restores the incoming random state.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/l_tnc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/label_trustworthiness_and_continuity.py)

## References

- [Hyeon Jeon, Yun-Hsin Kuo, Michaël Aupetit, Kwan-Liu Ma, Jinwook Seo (2024). Classes are Not Clusters: Improving Label-Based Evaluation of Dimensionality Reduction](https://doi.org/10.1109/TVCG.2023.3327187). Section 4.1 and §4.2.2, pairwise validation and DSC.
- [Hyeon Jeon, Michaël Aupetit, DongHwa Shin, Aeri Cho, Seokhyeon Park, Jinwook Seo (2022). Sanity Check for External Clustering Validation Benchmarks using Internal Validation Measures](https://arxiv.org/abs/2209.10042v1). Section 4.2, the CH-btw construction.
