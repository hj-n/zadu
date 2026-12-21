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

### DSC and the author scale

By default, `cvm="dsc"` uses [Distance Consistency](distance-consistency.md)
on just the two classes under consideration. A point succeeds if its own
class mean is strictly closer than the other mean. Both means include
all members of their class.

| DSC configuration | Nearest tie | Pair score for success fraction a |
| --- | --- | --- |
| Default, `tie_method="strict"` and `dsc_scale="accuracy"` | Failure | a |
| `tie_method="first_label"` | First label in sorted order wins | a |
| `dsc_scale="author"` | First label in sorted order wins | 2a − 1 |

The second row uses the 0.5.4 tie rule. The last row reproduces the
[research code’s scale](https://github.com/hj-n/ltnc/blob/a886f50e6106ca56f4d95cd0d52b21efb83f826d/src/ltnc/cvm.py#L6-L34).
It selects `first_label` automatically and rejects an explicit `strict`.
The manuscript’s 2(1 − error rate) equals 2a. Both transforms give
the same **differences** for fixed assignments. Compared with first-label
accuracy, the author scale doubles each directional loss. A decrease
from 1 to 1/3 in a single pair gives Label Trustworthiness −1/3 on the
author scale. ZADU retains negative scores.

### Moving from CH-btw to CH-A

**ZADU 0.6.0 replaces `cvm="ch_btw"` with `cvm="ch_a"`.**
The new formula changes the scores. Recompute both sides of a comparison
using the same class measure. Requests for `ch_btw` raise `ValueError`.
To reproduce historical CH-btw results, use ZADU 0.5.4 with the original
NumPy version, seed, row order and evaluation order.

Use `{"id": "l_tnc", "params": {"cvm": "ch_a"}}`. Omit both DSC options.
The standard [Caliński–Harabasz score](internal-validation-measure.md)
under `ivm` uses the original variance ratio and requires positive within-class scatter.

For each pair in each space, apply [Jeon et al. (2025), Section 5.1](https://doi.org/10.1109/TPAMI.2025.3548011).
Let n count the points in the pair, B be the between-class sum of squares,
and σ the population standard deviation of the **squared** distances to
the pair’s overall centroid. Using the deterministic 1/2 baseline of
equation (13) gives

~~~text
r = B / (n σ)
pair score = tanh((4.432010535838295 / 4) r exp(r)).
~~~

For two classes, the divisor in equation (8) uses q − 1 where the
[calibrated code](https://github.com/hj-n/clm/blob/927927f8e3cd8874fef056d06defbee215a55173/measures/calinski_harabasz.py#L26-L132)
uses q. Halve the code coefficient to use it with equation (8).
Expressing the adjusted logistic function as tanh supplies the other
factor of 1/2. CH-A uses no label shuffles or random seeds.

If σ is zero, the entire measure is undefined. The error identifies the
space and label pair. With positive σ, singleton classes and zero within-class
variation are allowed, and B = 0 gives a pair score of zero.

## Joint score bounds

For DSC accuracy and CH-A, the following bounds apply. The author scale
can violate their premise. With two classes, at least one of the two scores must equal 1. With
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
so LT and LC both equal 2/3. With `first_label` the first label wins centroid
ties. The same coordinates then give 5/6 in both directions.

A perfect pairwise result can coexist with a drop in overall DSC. In
[this six-point example](distance-consistency.md#what-pairwise-scores-miss),
each pair keeps its score of 1/2 while the all-class score falls to zero.

## Optimizing a projection

The optional PyTorch interface compares every class pair in both spaces.
Use `objective="trustworthiness"` to penalize lost separation,
`"continuity"` to penalize excess separation, or `"mean"` (default)
to minimize half the mean absolute change across all pairs. A pair
with unchanged score contributes zero gradient to either direction.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("l_tnc", cvm="dsc")], original)
projection, history = runner.optimize(
    init="pca", label=labels, objective="mean", temperature=0.05,
    steps=100, return_history=True,
)
scores = runner.measure(projection, label=labels)[0]
```

With `cvm="dsc"`, apply the same [soft DSC](distance-consistency.md#optimizing-a-projection)
to the original and projected rows of each pair. The two spaces share
a positive temperature (default 0.05). Each uses its own mean squared
radius about the pair mean. This gives zero loss for identical inputs.
A fully collapsed pair has zero scale and raises an error. For a zero
margin both tie methods award half credit during training. The author
scale doubles both penalties. History includes `soft_label_trustworthiness`
and `soft_label_continuity`. Call `measure()` for the exact tie policy.

With `cvm="ch_a"`, omit `temperature`. Both spaces use the CH-A formula
above. The derivative includes the centroids and population standard
deviation of squared radii. History includes `label_trustworthiness`
and `label_continuity`.

```python
runner = ZADU([make_spec("l_tnc", cvm="ch_a")], original)
projection, history = runner.optimize(
    init="pca", label=labels, objective="mean", steps=100, return_history=True
)
scores = runner.measure(projection, label=labels)[0]
```

For trainable coordinates `y`, call
`runner.loss(y, label=labels, objective="mean").backward()`.
The implementation uses PyTorch on CPU in float64 and transfers
the scalar and gradients to the input tensor's device and dtype.
It reuses the original pair scores for a fixed label partition and
temperature. Both directions and `loss` are recorded before training
and after each update, even for a single-direction objective.

Optimizing one direction can worsen the other. The sigmoid and tanh
can also saturate, leaving little gradient even with positive loss.
Preserving pairwise separation alone gives no guarantee that individual
points keep their original within-class neighbors.

## Verification

Lean proves the joint bounds under the stated pair-score assumption.
Run `python -m verification.lean_l_tnc` to audit the proof and replay
the exact DSC cases. The proof leaves the individual validation measures
outside its scope.

The DSC checks cover strict accuracy, first-label accuracy and the author
scale. The separate CH-A reference evaluates the logistic function and
reconstructs both directional means from the individual pair scores.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/l_tnc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/c4ce69fd563df7dc4b9798c19c415b1f8acad36a/src/zadu/measures/label_trustworthiness_and_continuity.py)

## References

- [Hyeon Jeon, Yun-Hsin Kuo, Michaël Aupetit, Kwan-Liu Ma, Jinwook Seo (2024). Classes are Not Clusters: Improving Label-Based Evaluation of Dimensionality Reduction](https://doi.org/10.1109/TVCG.2023.3327187). Section 4.1 and §4.2.2, pairwise validation and DSC.
- [Hyeon Jeon, Michaël Aupetit, DongHwa Shin, Aeri Cho, Seokhyeon Park, Jinwook Seo (2022). Sanity Check for External Clustering Validation Benchmarks using Internal Validation Measures](https://arxiv.org/abs/2209.10042v1). Section 4.2, the CH-btw construction.
- [Jeon et al. (2025). Measuring the Validity of Clustering Validation Datasets](https://doi.org/10.1109/TPAMI.2025.3548011). Section 5.1, equations (8)–(13), adjusted Caliński–Harabasz.
