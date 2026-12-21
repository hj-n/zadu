# Local Continuity Meta-Criteria

LCMC measures how much the original and projected neighborhoods overlap after
accounting for the overlap expected by chance.

A positive score means the two spaces share more neighbors than expected
by chance. Negative values mean fewer shared neighbors. Report `k` with
each score because both the baseline and the maximum depend on it.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "lcmc", "params": {"k": 10, "tie_method": "index"}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Use an integer `1 <= k < n`. The default `k=20` needs at least 21 rows.
Each anchor excludes itself. Other rows with the same coordinates remain
eligible. ZADU 0.6.0 accepts `tie_method="index"` as its only
tie policy. Both the standalone function and the runner order equal
distances by ascending row index. In 0.5.4, omit this argument.

For the standalone function, `knn_info=(original_ids, projected_ids)`
supplies precomputed neighbor IDs. Each table must contain at least `k`
columns in the desired order. Only the first `k` are used.

Set `return_local=True` on the runner for `local_lcmc`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

Let Xᵢ and Yᵢ contain the *k* nearest row IDs to anchor *i* before and after
projection. The local score is |Xᵢ ∩ Yᵢ| / k − k / (n − 1). The global score is
the mean over anchors.

Fix the original set and draw a uniform subset of size k from the other
m = n − 1 rows, without replacement. Each original neighbor has probability
k/m of being selected, giving k²/m shared neighbors in expectation.
Subtracting k/m from the overlap fraction gives an expected score of zero
under this sampling model. The correction always applies, including
when no distances are tied. It does not randomize the selection of tied neighbors.

The implementation counts shared IDs as integers. For a count c it computes
`(m × c − k²) / (k × m)`. For the global score it sums the counts first,
then computes `(m × sum(c) − n × k²) / (n × k × m)`. This gives the same
mathematical mean with one final division.

## Score range

For both local and global scores, the exact bounds over rankings are

```text
max(0, 2k − m) / k − k / m  ≤  LCMC  ≤  1 − k / m
```

With only m candidates, the two sets must share at least 2k − m IDs
whenever 2k exceeds m. For example, with four rows and k = 2, the two
sets share at least one of the three candidates. The smallest possible
score is then 1/2 − 2/3 = −1/6. Across all valid n and k the score
never falls below −1/2. At k = m every score is zero.

The global maximum occurs exactly when the two sets agree at every
anchor. Swapping the two spaces or changing the order within each
selected set preserves the score. A tie at the cutoff can change which
rows are selected when the input rows are reordered. For example, take
original coordinates `[0, 1, 4]` and projected coordinates `[0, 1, −1]`
at `k=1`. The first row has two equally close candidates in the projection.
Swapping the last two rows in both arrays changes the global score from
1/6 to −1/6 because the tie now selects a different neighbor.

## Optimizing a projection

The optional PyTorch interface maximizes a soft version of neighborhood
overlap. There is one loss, so omit `objective`. A fixed k gives the same
chance correction for every projection.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("lcmc", k=10)], original)
projection, history = runner.optimize(
    init="pca", temperature=0.05, steps=100, return_history=True
)
scores = runner.measure(projection)[0]
```

For a trainable float32 or float64 PyTorch coordinate tensor `y`, call
`runner.loss(y, temperature=0.05).backward()`. Both methods use a positive
temperature with default 0.05. Exclude the anchor and divide each row of
projected distances by its root mean square to obtain *z*. For each row
choose a threshold *t* so the sigmoid weights sum to k.

```text
a[j] = sigmoid((t − z[j]) / temperature)
row loss = 1 − sum of a[j] over original neighbors / k
soft LCMC = 1 − mean row loss − k / (n − 1)
```

The loss equals the mean fraction of weight assigned outside the original
neighborhood. The derivative includes the moving threshold and the RMS
scale. The history contains `loss` and `soft_lcmc` at initialization and
after each step. Use `measure()` for exact index-ordered scores. Improving
soft overlap can reduce exact overlap, and either can leave a few original
neighbors very far apart.

Original ties use the index policy. Equal projected distances receive
equal weights. At a cutoff tie this can differ from exact evaluation even
as temperature tends to zero. With distinct projected distances the limit
recovers exact LCMC. A low temperature can saturate the gradients.

When k = n − 1 the loss, score and gradient are zero. Otherwise a collapsed
projection has no RMS scale. First derivatives use CPU float64 or a
supported [MPS kernel](index.md#training-devices). The CPU path caches the
original neighbor IDs and streams projected rows, using O(nk) target
storage and O(n²) work per step at fixed embedding width and a bounded
number of threshold iterations.

## Verification

Lean proves the chance correction, bounds, maximum and invariances.
The [proofs and exact results](https://github.com/hj-n/zadu/tree/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/LCMC)
include a cutoff tie example. The numerical checks compare every
pointwise and global result with an exact fraction.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/lcmc.json` in the source checkout
for individual results.

[0.5.4 Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/local_continuity_meta_criteria.py)

## References

- [Lisha Chen, Andreas Buja (2009). Local Multidimensional Scaling for Nonlinear Dimension Reduction, Graph Drawing, and Proximity Analysis](https://doi.org/10.1198/jasa.2009.0111). Pages 212–213, adjusted overlap in equation (10).
