# Neighborhood Hit

Neighborhood Hit asks how often a point in the projection has the same class as a
nearby point.

`neighborhood_hit` is a fraction between 0 and 1. Higher values mean stronger local class agreement. A large majority class can give a high score even when the layout carries little class information. Compare layouts with the same labels and neighborhood size.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "nh", "params": {"k": 10, "tie_method": "index"}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Use an integer `1 <= k < n`. The default `k=20` needs at least 21 rows.
Supply one label per row. A single class is valid and gives 1. Distinct
labels on every row give 0. The runner takes the original array, but NH
only uses the projection and labels.

Each row excludes itself. Other rows with the same coordinates remain
eligible. ZADU 0.6.0 accepts `tie_method="index"` as its only
tie policy. Equal distances are ordered by ascending row index. In 0.5.4,
omit this argument.

Set `return_local=True` on the runner for `local_neighborhood_hit`. Each [pointwise array](../guides/local-scores.md) follows input row order.

### Precomputed neighbors

The standalone function accepts projected neighbor IDs through `knn_emb_info`
or `knn_info`. Supply only one. For a pair of original and projected ID
tables, NH uses the second. The projected table must have one row per
observation and between `k` and `n − 1` columns. ZADU checks that the IDs
follow Euclidean distance and row index order in the projection. It uses
only the first `k` columns to count matches.

When requesting multiple neighborhood sizes through `ZADU`, the runner
builds one projected table at the largest requested size and uses the
corresponding prefix for each score.

## Definition

Let Yᵢ be the projected neighbors of row i and ℓᵢ its label. Count the rows j in
Yᵢ with ℓⱼ = ℓᵢ and divide by k. Average the resulting fractions over all n rows,
giving each observation equal weight. The implementation counts matches
as integers and divides the total by `n × k` for the global score.

The original distances play no role. For a preservation question, use
[Trustworthiness and Continuity](trustworthiness-continuity.md) alongside this
score.

## Class sizes and chance agreement

For a point in a class of size s, there are only s − 1 other members of
that class and n − s candidates with different labels. This limits the
local score to

```text
max(0, k − (n − s)) / k  ≤  NHᵢ  ≤  min(k, s − 1) / k
```

For example, a member of a three-point class can score at most 0.2 with
`k=10`. The global score reaches 1 exactly when every selected neighbor
shares its anchor's label. It reaches 0 exactly when none does.

To interpret a score, hold the projected neighborhoods fixed and shuffle
the labels uniformly across rows. For class counts n_c the expected score is

```text
E[NH(k)] = NH(n − 1) = sum_c n_c (n_c − 1) / (n (n − 1))
```

This expectation is the same for every valid k. With nine points in one
class and one in the other, the expected score is 0.8. An observed score
can vary with k. ZADU returns the raw fraction without subtracting this
baseline.

Renaming classes consistently and changing the order within a selected
neighborhood leave the score unchanged. At a tied cutoff, reordering
input rows can change which neighbors are selected. For example, take
one-dimensional positions `[0, 1, −1]` with labels `[A, A, B]` and `k=1`.
The first row selects the other A and the global score is 2/3. Swapping
the last two rows together with their labels makes B the first row's
neighbor and reduces the score to 1/3.

## Optimizing a projection

The optional PyTorch interface maximizes soft agreement with fixed class
labels. This is supervised learning. The initial coordinates may come
from the original data, but the loss uses only the projection and labels.
To check preservation, also evaluate original neighbors within each class.
A permutation of coordinates within a class leaves soft NH unchanged and
can alter the identities of every nearby point.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("nh", k=10)], original)
projection, history = runner.optimize(
    init="pca", label=labels, temperature=0.05, steps=100, return_history=True
)
scores = runner.measure(projection, label=labels)[0]
```

For a trainable float32 or float64 PyTorch coordinate tensor `y`, use
`runner.loss(y, label=labels, temperature=0.05).backward()`. Both calls
require labels. Omit `objective`. Temperature must be positive and defaults
to 0.05. For each anchor i, exclude i and divide projected distances by
their row root mean square to obtain z. Choose t so the weights sum to k.

```text
a[j] = sigmoid((t − z[j]) / temperature)
row loss = sum of a[j] over j with label[j] ≠ label[i], divided by k
soft NH = 1 − mean row loss
```

History records `loss` and `soft_neighborhood_hit` at initialization and
after every step. Exact `measure()` keeps index ties. Equal distances get
equal soft weights. As temperature approaches zero, soft NH converges
to the exact score when no tie crosses the cutoff. Very small temperatures
can give vanishing gradients. Exact NH may reach 1 while training still
moves points within each class.

With one class, unique labels for all points, or k = n − 1, the score
is constant with zero gradient, even if all points coincide. Otherwise
a collapsed projection has no RMS scale. The CPU float64 kernel computes
first derivatives through both the threshold and RMS scale. Supported
[MPS kernels](index.md#training-devices) also compute these derivatives.
The CPU kernel stores O(n) label IDs, streams
one row per worker and takes O(n²) work per step at fixed embedding
width and a bounded number of threshold iterations.

## Verification

The [Lean proofs and exact results](https://github.com/hj-n/zadu/tree/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/NH)
cover the four mathematical properties above. The numerical checks compare
global and pointwise scores with exact fractions and include ties, singleton
classes and the full neighborhood.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/nh.json` in the source checkout
for individual results.

[0.5.4 Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/neighborhood_hit.py)

## References

- [F.V. Paulovich, L.G. Nonato, R. Minghim, H. Levkowitz (2008). Least Square Projection: A Fast High-Precision Multidimensional Projection Technique and Its Application to Document Mapping](https://doi.org/10.1109/TVCG.2007.70443). Section 4.2, Figures 10 and 12.
- [Mateus Espadoto, Rafael M. Martins, Andreas Kerren, Nina S. T. Hirata, Alexandru C. Telea (2021). Toward a Quantitative Survey of Dimension Reduction Techniques](https://doi.org/10.1109/TVCG.2019.2944182). Postprint Section 6.1 and Table 5.
