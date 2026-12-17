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
from zadu import ZADU

original, t = make_swiss_roll(n_samples=150, random_state=42)
projection = np.column_stack((t, original[:, 1]))

specs = [{"id": "topo", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Use an integer `1 <= k < n` or `None`. The default is `k=20`. Each row excludes itself. Equal distances are ordered by row index.

## Definition

At anchor i and rank r, let a be the original neighbor and b the projected
neighbor. Write X(j) and Y(j) for distances from i to j in the respective spaces.

Form Qᵣ = [X(b) / X(a)] × [Y(b) / Y(a)]. For each prefix length t from 1 through
k, compute (log Q₁ + … + log Qₜ) / (2t) using natural logarithms. Average over all
anchors and all prefix lengths.

The two ratios compare the same pair of neighbors in different geometries.
Independent uniform changes of scale cancel. Use distinct locations in each space
to keep every selected length positive.

## Can zero hide complete neighbor loss?

Yes. Take a 21 × 21 grid with slightly uneven spacing. Stretch the vertical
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

## Verification

The reference evaluates the equivalent harmonic weighting of each log ratio. The
fixtures cover a single rank, an intermediate cutoff and all other rows.
Six additional grids check the neighbor sets and reciprocal ratios with
integer squared distances before comparing both API scores with zero.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/topo.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/topographic_product.py)

## References

- [Hans-Ulrich Bauer, Klaus Pawelzik, Theo Geisel (1991). A Topographic Product for the Optimization of Self-Organizing Feature Maps](https://papers.nips.cc/paper_files/paper/1991/hash/389bc7bb1e1c2a5e7e147703232a88f6-Abstract.html). Section 2.2, equations (4)–(9).
- [H.-U. Bauer, K.R. Pawelzik (1992). Quantifying the neighborhood preservation of self-organizing feature maps](https://doi.org/10.1109/72.143371). Two-author manuscript, §3, equations (3.3)–(3.12).
