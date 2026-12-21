# Kullback–Leibler Divergence

`kl_div` computes forward KL from an input distribution P to an
embedding distribution Q. The score is ∑ P log(P/Q) in nats. A zero P
contributes zero. Lower is better, with zero for equal distributions.
Swapping the spaces can change the score.

**Choose what the probabilities represent.** Keep that choice and its
parameters fixed when ranking projections. The three scores use different
probability spaces and are on different scales.

| `method` | Probabilities | Parameters |
| --- | --- | --- |
| `"density"` (default) | One density share per row | `sigma=0.1` |
| `"sne"` | One distribution of neighbors per row | `perplexity=30` |
| `"tsne"` | One distribution over ordered pairs | `perplexity=30`, `scale="none"` or `"optimal"` |

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU, make_spec

specs = [
    make_spec("kl_div"),
    make_spec("kl_div", method="sne", perplexity=30),
    make_spec("kl_div", method="tsne", perplexity=30),
    make_spec("kl_div", method="tsne", perplexity=30, scale="optimal"),
]
runner = ZADU(specs, original)
scores, sne, tsne, optimal = runner.measure(projection)
scale_info = runner.last_run_info["metrics"][3]["kl_div"]
```

Every call returns the global key `kl_divergence`. Supply only parameters
for the selected method. The NumPy runner shares input probabilities at
the same perplexity across SNE and t-SNE and reuses the output distances.
The runner replaces each private input distance row with its fitted
conditional probabilities. For large t-SNE inputs it combines the two
directions of each pair in row order and evaluates the loss in blocks
with one global normalization. The final rounding can depend on the
summation order. Both neighborhood methods still use quadratic memory.
The density method shares its row vectors with TopoAE DTM at the same
bandwidth.

## Density

For each space, let D be the largest pair distance. At row i sum exp(−(dᵢⱼ / D)² /
σ) over all j, including the row itself. Divide these sums by their total across
rows. The resulting vectors p and q assign a share of the total mass to each
original and projected observation, respectively.

Use a positive `sigma`, default 0.1. Smaller values emphasize shorter distances. Each space needs a positive diameter. Resizing either layout uniformly preserves the mass vectors. Keep the same bandwidth and row correspondence across comparisons.

Compute ∑ᵢ pᵢ log(pᵢ / qᵢ). Each self term contributes one to its row’s kernel
sum, so every mass is positive. Two different shapes can have the same relative
densities. Use [Distance-to-Measure](distance-to-measure.md) for a symmetric
comparison of the same shares.

The direct function retains positional `sigma`, `distance_matrices` and
`densities` for this method. Provide at most one pair of caches, input
then embedding. Each distance matrix must be n by n, finite, symmetric
and nonnegative, with a zero diagonal and positive diameter. Each density
vector must have n finite positive entries summing to one within 10⁻¹².

For close masses, ZADU sums q[(1+t) log(1+t) − t] over rows, with
t = (p−q)/q. A series near zero preserves small positive divergences
that can disappear in a sum of signed terms.

### Can density KL miss a change in every nearest neighbor?

Yes. Consider four points at (0, 0), (1, 0), (1, 2), (0, 2). Swap the
positions of the second and third points. Every corner still has the
same three distances 1, 2 and √5, so all four density shares remain 1/4
at every positive bandwidth. Both density KL and TopoAE DTM are zero.

Yet each point's nearest neighbor is now its former farthest neighbor.
At k = 1 trustworthiness and continuity are both zero. Check neighborhood
scores separately when the identities of nearby points matter.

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

## SNE and t-SNE

Both methods fit the original neighbor probabilities p(j|i) by normalizing
exp(−βᵢ dᵢⱼ²) within each row, excluding the anchor. Choose βᵢ so that the
row entropy is log(perplexity). The projection is scored as supplied.
There is no second bandwidth fit or training step.

**SNE** uses q(j|i) proportional to exp(−dᵢⱼ²) within each projected row.
The score is the **sum** of the n conditional divergences. The sample
count and the coordinate units affect its magnitude. Extremely large
output separations can produce a loss outside float64 range. In that case
the function raises an arithmetic error.

**t-SNE** compares symmetric probabilities over all ordered pairs i ≠ j.
For projected distances d and a positive scale α,

```text
Pᵢⱼ = (p(j|i) + p(i|j)) / (2n)
wᵢⱼ = 1 / (1 + α² dᵢⱼ²)
Qᵢⱼ = wᵢⱼ / ∑ₖ≠ₗ wₖₗ
```

At `scale="none"`, α is 1. In either neighborhood method a collapsed
projection has uniform output probabilities.

## Experimental PyTorch loss and refinement

Install `zadu[torch]` and select one density, SNE or fixed-scale t-SNE specification.
The example starts from the [quickstart](../getting-started/quickstart.md)
projection and refines a private copy of its coordinates.

```py
from zadu import ZADU, make_spec

spec = make_spec("kl_div")  # Density KL with sigma=0.1
# To optimize a neighborhood score, choose one of the following instead.
# spec = make_spec("kl_div", method="sne", perplexity=30)
# spec = make_spec("kl_div", method="tsne", perplexity=30, scale="none")
runner = ZADU([spec], original)
embedding, history = runner.optimize(
    init=projection, steps=1000, lr=0.1, return_history=True
)
score = runner.measure(embedding)[0]["kl_divergence"]
```

For a trainable float32 or float64 PyTorch tensor `y`, call
`runner.loss(y).backward()` to propagate gradients through the embedding.
The loss is the same KL in nats as the score. Both `history["loss"]` and
`history["kl_divergence"]` include the initial value and every update.

The input distribution is computed once. Each forward pass recomputes
the projected distribution from the current coordinates.

- Density KL includes each point in its own kernel sum. The gradient
  accounts for changes in the diameter and in the total density. Where
  multiple pairs attain the maximum, autograd splits the derivative
  equally among them. This is a choice at a possible nonsmooth point.
  Uniform rescaling preserves the loss. Both diameters must be positive.
- SNE excludes the anchor and normalizes Gaussian weights within each row. The loss is
  the **sum** of all conditional KL values. Divide the reported value by
  `len(original)` for a per-point summary. Scaling this loss for training
  also scales its gradient.
- t-SNE excludes self-pairs and normalizes all Student weights together. A per-point
  SNE average and the t-SNE score describe different distributions.
  Use the same scoring method for every layout in a comparison.

Scaling the coordinates changes both SNE and t-SNE. Collapsing all points
gives a uniform Q and zero gradient for these two objectives. All three
methods require a noncollapsed start for `optimize()`.

The [coordinate optimizer](stress.md#optimize-coordinates) defaults to
CPU float64 Adam without random jitter or early exaggeration. Only t-SNE
with `scale="none"` supports [MPS optimization](index.md#training-devices).
Other solvers can
reach different layouts with the same objective. Pair storage grows
quadratically with the sample count. Use float64 for numerical checks.
For t-SNE, `scale="optimal"` remains available through `measure()` only.

## Which perplexities are possible?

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

A target outside the common range raises `ValueError`. This also applies
to the default 30 on fewer than 31 observations. Fractional values are
allowed. Tied nearest neighbors share mass equally at the lower limit.

## Scale optimization

Use `scale="optimal"` to estimate the infimum of t-SNE KL over positive
embedding scales. This comparison removes overall scale. A finite
minimizer need not exist.

```python
from zadu.measures import kl_divergence as kl

result, info = kl.measure(
    original, projection, method="tsne", perplexity=30,
    scale="optimal", return_info=True
)
location = info["location"]
alpha = info["alpha"]
```

`unscaled` gives the score at α = 1. `location` identifies the selected
candidate. Near a tie, several scales may yield indistinguishable scores.

| `location` | Interpretation |
| --- | --- |
| `finite` | A finite scale was selected. Use `log_alpha` if `alpha` is outside float64 range. |
| `zero` | As α tends to zero, Q becomes uniform. |
| `infinity` | As α grows, Q approaches normalized inverse squared distances. If some pairs coincide, only those pairs retain mass. |
| `constant` | All output pair distances are equal. Every scale gives the same score. |

`alpha` is `None` for a limit or constant objective. At infinity, positive
input mass on a pair that loses all output mass makes the limiting loss
infinite. Such a limit cannot win.

The search works in log squared scale, compares both limits and subdivides
intervals that could still improve the best score. Its target is **10⁻⁸
nats of search error** for fixed input probabilities in real arithmetic.
This excludes probability fitting and floating-point rounding. Above 5,000
positive unordered pairs, the search uses a second-order approximation in
log squared distance and re-evaluates the chosen finite candidate on all
pairs. The runner reports `subdivisions`. Exceeding 100,000 subdivisions
raises `ArithmeticError`. The [verification notes](https://github.com/hj-n/zadu/blob/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/KL/README.md)
explain the bounds.

## Can a scale search assume one minimum?

No. In the t-SNE objective, rescaling the projected coordinates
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
interval. The [Lean proof](https://github.com/hj-n/zadu/blob/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/KL/README.md)
uses exact comparisons and gives the input coordinates. The sampled
scales illustrate the inequalities and need not be the minimizers.

## Verification

Run `python -m verification.lean_kl_div` for the three proofs, 20 geometry
checks and 40 API comparisons. Independent calculations use rational
intervals for density KL, scalar conditional probabilities for SNE and
ordered pairs for t-SNE. The proofs cover the density bounds, feasibility
and multiple minima. The scale optimizer is tested numerically.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/kl_div.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/3a040b215cf7d432229003faa47cb7ee09a2fb2f/src/zadu/measures/kl_divergence.py) · [Scale search](https://github.com/hj-n/zadu/blob/3a040b215cf7d432229003faa47cb7ee09a2fb2f/src/zadu/kernels/kl_scale.py)

## References

- [S. Kullback, R. A. Leibler (1951). On Information and Sufficiency](https://doi.org/10.1214/aoms/1177729694). Equation (2.4), relative information.
- [Moor et al., Topological Autoencoders, version 1](https://arxiv.org/pdf/1906.00722v1#page=7). Section 5.2, Definition 1, equations (10)–(11).
- [Michael Moor, Max Horn, Bastian Rieck, Karsten Borgwardt (2020). Topological Autoencoders](https://proceedings.mlr.press/v119/moor20a.html). Section 5.1.3, p. 6.
- [Moor et al., Topological Autoencoders, evaluation code](https://github.com/BorgwardtLab/topological-autoencoders/blob/db4069a62693320ff22de3373aed8b28543f50a0/src/evaluation/measures_optimized.py#L209-L236). Kernel and probability vectors.
- [Hinton and Roweis (2002). Stochastic Neighbor Embedding](https://papers.nips.cc/paper_files/paper/2002/hash/6150ccc6069bea6b5716254057a194ef-Abstract.html). Section 2, equations (1)–(5).
- [Van der Maaten and Hinton (2008). Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html). Sections 2–3.
- [Smelser, Gunaratne, Miller and Kobourov (2026). How Scale Breaks “Normalized Stress” and KL Divergence](https://doi.org/10.1109/TVCG.2026.3657654). [Preprint v1, section IV-B](https://arxiv.org/pdf/2510.08660v1#page=7), scale-normalized KL. ZADU includes both limits and uses its own interval search.
