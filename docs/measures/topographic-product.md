# Topographic Product

Topographic Product compares the distances to the neighbors selected at each rank
in the two spaces. It summarizes a succession of neighborhood sizes, from one up
to the requested cutoff.

`topographic_product` is a signed logarithmic score. Zero is the target. Positive and negative log terms can cancel, so inspect neighborhood scores as well. Choose `k=None` or `k=n-1` to include every rank.

## Usage

Use a seeded Swiss roll with distinct rows. The projection uses the roll
parameter and the height of each observation.

```python
import numpy as np
from sklearn.datasets import make_swiss_roll
from zadu import ZADU, make_spec

original, t = make_swiss_roll(n_samples=150, random_state=42)
projection = np.column_stack((t, original[:, 1]))

specs = [make_spec("topo"), make_spec("topo", k=None, ties="index")]
runner = ZADU(specs, original)
scores, full = runner.measure(projection)
```

## Choosing the cutoff

The first specification averages over neighborhood sizes 1 through 20.
This default requires at least 21 rows. An integer cutoff must satisfy
`1 <= k < n`. The second specification uses the paper's full range from
1 through `n-1`. In this example the two cutoffs are 20 and 149.

In 0.6.0, both specifications share one pair of neighbor
tables. The full range requires quadratic storage for the neighbor IDs.
The `topographic_product_statistics` resource in `runner.last_run_info`
records `n`, the largest effective `k`, all `requested_ks` and `ties`.

Each row excludes itself. The only supported tie policy, `ties="index"`,
puts the lower row index first at equal positive distances. Reordering
tied observations can change the score. For example, at `k=1` the positions
(0, 1, 2) and (0, 1, 3) give zero. Reversing both row orders gives
−ln(2)/6. Duplicate locations in either space make the product undefined.

## Definition

At anchor i and rank r, let a be the original neighbor and b the projected
neighbor. Write X(j) and Y(j) for distances from i to j in the respective spaces.

Form Qᵣ = [X(b) / X(a)] × [Y(b) / Y(a)]. For each prefix length t from 1 through
k, compute (log Q₁ + … + log Qₜ) / (2t) using natural logarithms. Average over all
anchors and all prefix lengths.

The two ratios compare the same pair of neighbors in different geometries.
Independent uniform changes of scale cancel. Use distinct locations in each space
to keep every selected length positive.

The implementation subtracts logs of distances separately in each
space. This keeps the score finite even when forming an individual ratio
would overflow. Euclidean order uses squared distances of the stored
coordinates, with integer comparisons for ambiguous ranks. When you
supply distance matrices to the standalone function, their entries
determine the lengths. Rounding them can introduce additional ties.
Optional neighbor tables supply the order for those matrices.

## Interpreting the sign

Bauer and Pawelzik used the sign to assess the output dimension of
trained self-organizing maps. They associated negative scores with too
few dimensions and positive scores with too many. On an arbitrary
projection the sign can change with the cutoff alone. Original positions
(0, 1, 3, 4) and projected positions (0, 3, 8, 1) illustrate this.

| Cutoff | Topographic Product |
| --- | ---: |
| 1 | +0.097236 |
| 2 | −0.040826 |
| 3 (full) | −0.027217 |

At the last rank both lists contain all other observations. The final
prefix contributes zero and still counts in the average. Report both
the sample count and the cutoff when comparing scores.

## Can zero hide complete neighbor loss?

Yes. Take original positions (0, 1, 3, 4) and projected positions
(0, 4, 3, 1). The nearest-neighbor IDs change from (1, 0, 3, 2) to
(3, 2, 1, 0) using zero-based indices. The signed average is zero
for all three cutoffs.

The same effect occurs on a 21 × 21 grid with slightly uneven spacing. Stretch the vertical
axis in the original and the horizontal axis in the projection. Each point's
20 nearest neighbors now lie along a different axis. At the default `k=20`,
**none of the 8,820 directed neighbor relationships survive**, yet the exact
Topographic Product is zero.

Transposing row and column indices exchanges the two distance orders. At
each rank the two corresponding ratios are reciprocals, so their logarithms
cancel. Increasing the cutoff to include every other observation still
gives zero. If neighbor identity matters, compare the top-k sets directly
or inspect [Trustworthiness and Continuity](trustworthiness-continuity.md).

The same construction works for any positive k. Set m = k + 1, use axis
coordinates u(i) = m²i + i² for 0 ≤ i < m and give row (i, j) the coordinates
(u(i), m³u(j)) in the original and (m³u(i), u(j)) in the projection.
There are no distance ties at any anchor. Zero overlap holds through k.
The signed score is zero at every valid cutoff.

## Optimizing a projection

The optional PyTorch interface minimizes the **square of the signed
global score**, TP². Keep the sign when inspecting training history.
The optimizer recomputes projected neighbor IDs at every update. It
holds the selected order fixed while differentiating the log distances.
This gives a first derivative wherever the ordering stays unchanged.
At a positive tie, the index rule selects a branch. An order change can
cause the score to jump.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("topo", k=20, ties="index")], original)
projection, history = runner.optimize(
    init="pca", steps=100, lr=0.03, return_history=True
)
scores = runner.measure(projection)[0]
```

For trainable coordinates `y`, call `runner.loss(y).backward()`.
Omit `label`, `objective` and `temperature`. Both spaces require distinct
locations. Set `k=None` for the full range. The last prefix contributes
zero to both the score and its derivative.

History contains `loss` and signed `topographic_product` at initialization
and after each update. A smaller loss can coincide with fewer original
neighbors retained. With exact cancellation the gradient is zero, even
on the disjoint grid above. For a separate check, evaluate
[LCMC](local-continuity-meta-criteria.md) at a local cutoff.

The first-order implementation uses CPU float64 and transfers the scalar
and gradient to the input tensor's device and dtype. It reuses original
neighbor IDs and can cache a table of original log distances up to 64 MiB.
Larger tables use blockwise evaluation. A full-range run still requires
quadratic storage for neighbor IDs.

## Verification

The independent reference orders exact squared distances and combines
squared ratios across anchors as fractions. It then weights each rank's
logarithm by the sum of reciprocal prefix lengths that include the rank.
The 23 examples include six grids with exact cancellation checked by
Lean, as well as positive ties, extreme scales and the full range.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/topo.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/12f081023e96fdcb2b54fcf1520eb1cc93cfed94/src/zadu/measures/topographic_product.py)

## References

- [Hans-Ulrich Bauer, Klaus Pawelzik, Theo Geisel (1991). A Topographic Product for the Optimization of Self-Organizing Feature Maps](https://papers.nips.cc/paper_files/paper/1991/hash/389bc7bb1e1c2a5e7e147703232a88f6-Abstract.html). Section 2.2, equations (4)–(9).
- [H.-U. Bauer, K.R. Pawelzik (1992). Quantifying the neighborhood preservation of self-organizing feature maps](https://doi.org/10.1109/72.143371). Two-author manuscript, §3, equations (3.3)–(3.12).
