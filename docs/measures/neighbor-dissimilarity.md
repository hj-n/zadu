# Neighbor Dissimilarity

Neighbor Dissimilarity compares how many neighbors each pair of rows has in
common. A pair can share many neighbors even when the two rows are outside each
other’s nearest-neighbor lists.

`neighbor_dissimilarity` is nonnegative. Zero means that the two shared-neighbor count matrices agree. Different graphs can produce the same counts. Compare scores at fixed sample count and `k`.

## Choosing the graph mode

**The default in 0.6.0 is `graph_mode="directed"`.** This is
the binary graph used for Neighbor Dissimilarity in equation (3).
When comparing with ZADU 0.5.4, select `graph_mode="undirected"` to
keep the earlier graph convention. Report the mode alongside `n` and `k`.

| Mode | Neighbors of row i |
| --- | --- |
| `directed` (default) | Exactly the k rows selected by i |
| `undirected` | The selected rows plus every row that selected i |

For example, take original coordinates `[0, 1, 3, 7]` and projected
coordinates `[1, 0, 7, 3]` at `k=1`. There are no distance ties.
ND is √2 for the directed graphs. The unions have the same shared
counts, so undirected ND is zero.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [
    {"id": "nd", "params": {"k": 10}},
    {"id": "nd", "params": {"k": 10, "graph_mode": "undirected"}},
]
scores, union_scores = ZADU(specs, original).measure(projection)
```

Use an integer `1 <= k < n`. The default `k=20` needs at least 21 rows.
Each row excludes itself. The only supported tie policy is
`tie_method="index"`, which breaks ties by ascending row index. ZADU
0.5.4 accepts neither `graph_mode` nor `tie_method`.

## Definition

In each space, connect each row to its k nearest neighbors with directed edges of weight 1. For the undirected option, include an edge both ways whenever either row selects the other. Let Sᵢⱼ count the outgoing neighbors shared by i and j. Set the diagonal to zero.

Compute D = (S<sub>X</sub> − S<sub>Y</sub>)/k. Keep the positive entries in one matrix and the magnitudes of the negative entries in another, setting all other entries to zero. The score is the larger of their Frobenius norms. Each norm includes both halves of the matrix.

For the binary adjacency matrix A, shared counts come from A Aᵀ.
The implementation accumulates the squared positive and negative changes
in **unscaled integer counts** separately. If the two sums are P and M,
the score is `sqrt(max(P, M)) / k`. The divisor remains k even when the
union gives some rows more than k neighbors.

### Precomputed neighbors and weights

The standalone function accepts `knn_info=(original_ids, projected_ids)`
for ordered neighbor tables. It uses the first k columns. Alternatively,
`snn_info=(original_counts, projected_counts)` supplies unscaled, symmetric
shared-count matrices with a zero diagonal. Supply matrices constructed
for the requested mode and k. Structural checks alone cannot establish
which graph produced a matrix.

ND always uses binary edges. The separate `zadu.measures.utils.knn.snn`
helper accepts `directed=True` or `False` independently of `weighting`.
The default `weighting="binary"` assigns 1 to each edge. To reproduce
the 0.5.4 directed helper, choose `directed=True, weighting="rank"`.
This assigns weights k, …, 1 in nearest-first order. With rank weights
and an undirected union, reciprocal edges keep the larger weight.
Weighted products are unsuitable as binary ND counts.

## Range and sample size

ND has no finite upper bound that applies to all sample sizes. For fixed
`n` and `k` the following bounds apply to both binary graph conventions.
Let L = max(0, 2k − n). Use U = min(k, n − 2) for the directed graph
and U = n − 2 for the undirected union.

```text
0 ≤ ND ≤ √(n(n − 1)) (U − L) / k
```

This bound can be loose. At `k = n − 1` the score is always zero.
At `k = 1` the exact maximum for symmetric distances with index ties
is `√((n − 1)(n − 2))` in both modes. For example, with five rows the
aligned coordinates `X = (0, 0, 0, 0, 0)` and `Y = (2, 1, 1, 0, 0)`
attain `√12`.

Sample size matters even if the same pattern repeats. Make m separate
copies of both layouts, keeping the same k neighbors within each copy
and no edges between copies. ND grows by a factor of √m. Four such
copies double the score. Compare layouts at fixed `n`, `k` and graph mode.

## What zero means

ND is zero exactly when every pair of distinct rows shares the same
number of neighbors in both spaces. The identities of those neighbors
can change completely.

For example, consider the following aligned observations at `k=1`.

| Row | Original coordinate | Projected coordinate | Original nearest row | Projected nearest row |
| --- | ---: | ---: | --- | --- |
| A | 0 | 0 | B | C |
| B | 1 | 7 | A | D |
| C | 7 | 1 | D | A |
| D | 9 | 9 | C | B |

All four nearest neighbors change. Each space consists of two mutual
pairs, so no two distinct rows share a neighbor. Both shared-neighbor
matrices have only zeros after clearing the diagonals. ND is exactly
zero, with no ties in either space. To measure overlap between the
actual neighbor lists, see [LCMC](local-continuity-meta-criteria.md).

## Optimizing a projection

The optional PyTorch interface minimizes **squared soft ND**. Lower scores
indicate closer agreement in the numbers of shared neighbors. To check
whether the identities of the neighbors also agree, evaluate LCMC alongside
exact ND.

```python
from zadu import ZADU, make_spec

spec = make_spec("nd", k=10, graph_mode="directed")
runner = ZADU([spec], original)
projection, history = runner.optimize(
    init="pca", steps=100, temperature=0.05, return_history=True
)
scores, overlap_scores = ZADU([spec, make_spec("lcmc", k=10)], original).measure(projection)
```

For a trainable float32 or float64 PyTorch coordinate tensor `y`, call
`runner.loss(y, temperature=0.05).backward()`. Both methods take a
positive temperature, defaulting to 0.05. Omit `label` and `objective`.
Use `graph_mode="undirected"` for the union in both spaces.

Apply the same soft top-k rule separately to the original and projected
distances. In each row, exclude the anchor, divide distances by their root
mean square to obtain z, and choose a threshold t so the weights sum to k.

```text
A[i,j] = sigmoid((t[i] − z[i,j]) / temperature), A[i,i] = 0
B = A                                    (directed)
B[i,j] = A[i,j] + A[j,i] − A[i,j] A[j,i] (undirected)
S = B Bᵀ with the diagonal cleared
D = (S_original − S_projected) / k
loss = max(sum(max(D, 0)²), sum(min(D, 0)²))
soft_neighbor_dissimilarity = sqrt(loss)
```

The sums include both triangles. At equal energies the derivative is the
average of the two branches. The implementation differentiates the
threshold and scale, and uses a zero norm derivative for coincident pairs.
The full neighborhood k = n − 1 has zero loss and gradient. Otherwise a
fully collapsed space lacks an RMS scale and raises an error.

History includes `loss` and `soft_neighbor_dissimilarity` before training
and after each step. The soft score depends on distance gaps in both
spaces. Identical Euclidean inputs give zero. In the absence of cutoff
ties in either space, the soft score approaches exact ND as temperature
tends to zero. A cutoff tie receives equal soft weights, while `measure()`
selects by index. The exact score can worsen even as the loss falls.
Check it on the final projection and at intermediate steps when possible.

First derivatives use CPU float64 or a supported [MPS kernel](index.md#training-devices).
The CPU implementation caches the original shared matrix for the
latest temperature. Dense products require O(n³) work per optimization step
at fixed projection width and O(n²) memory. This cost applies to training.
Exact evaluation continues to use binary graphs and sparse products.

## Verification

The [Lean proofs and counterexample](https://github.com/hj-n/zadu/tree/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/ND)
cover both the directed binary graph in equation (3) and the undirected
union used by ZADU 0.5.4. Both entry points check both modes.
Zero scores must match exactly. For nonzero scores on the public examples,
the tests check the absolute tolerance and a limit of two units in the
last place (ULPs) at the nearest binary64 value.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/nd.json` in the source checkout
for individual results.

[0.5.4 implementation of the undirected union](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/neighbor_dissimilarity.py)

## References

- [Takanori Fujiwara, Yun-Hsin Kuo, Anders Ynnerman, Kwan-Liu Ma (2023). Feature Learning for Nonlinear Dimensionality Reduction toward Maximal Extraction of Hidden Patterns](https://doi.org/10.1109/PacificVis56936.2023.00021). Section 5.2.1, equation (3), shared-neighbor dissimilarity.
