# Local Procrustes

How much of a neighborhood’s shape survives projection? Local Procrustes
fits each group of original neighbors to the projection of those same
observations. The score is a nonnegative residual. Lower is better, and
values above one are possible.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "proc", "params": {"k": 10, "tie_method": "index"}}]
scores = ZADU(specs, original).measure(projection)[0]
```

The global result key is `procrustes`. Use an integer `2 <= k < n`.
The default is `k=20`. The projection needs at least one dimension and
at most as many as the input. Each original neighborhood must have
positive variance. A constant projection is allowed and gives a score of one.

## Definition

For anchor i, take the k closest original rows by Euclidean distance,
excluding i. Break ties by ascending row index (`tie_method="index"`).
Use the same IDs in the same order to gather the projected rows.
Subtract each patch’s own centroid to obtain matrices A and B.

Write AᵀB = UΣVᵀ for the thin singular value decomposition and R = UVᵀ.
The row residual in equation (4) is ‖A − BRᵀ‖²<sub>F</sub> / ‖A‖²<sub>F</sub>.
Average these residuals across anchors. The fit allows translation, rotation
and reflection. It has no free scale factor, so doubling every length in
an otherwise congruent patch gives a residual of one.

The standalone function accepts an original neighbor table through `knn_info`.
The table must follow the Euclidean index order above. For a supplied
`(original, embedded)` pair it uses only the first table. Only its first
k columns contribute. The runner shares one original table across projections.

## Coordinate optimization (experimental)

Install `zadu[torch]` and select a single `proc` specification. Both
`loss()` and `optimize()` minimize the local Procrustes score above.
The optional history has identical `loss` and `procrustes` lists,
including the initial score and the score after each update.

```py
from zadu import ZADU, make_spec

runner = ZADU([make_spec("proc", k=20)], original)
embedding, history = runner.optimize(
    init=projection, steps=1000, lr=0.1, return_history=True
)
print(history["procrustes"][-1])
```

For direct differentiation use `runner.loss(y)` with a float32 or
float64 PyTorch coordinate tensor. The runner reuses the original
neighbor IDs and centers the corresponding projected rows at each
step. When the input has more than k features, a QR factorization
reduces each fixed patch to k columns while preserving the fit.

The **first-order** derivative uses the optimal alignment at the
current coordinates. Holding that alignment fixed when taking the
derivative avoids differentiating singular vectors at repeated singular
values. Higher-order derivatives are unsupported. Supported 2D fits
can run on CPU or [MPS](index.md#training-devices). The general MPS
fallback computes the small SVD on CPU.

- A rank-deficient cross-product can have several optimal alignments.
  Only numerically nonzero singular directions contribute to the
  alignment term of the selected gradient. A constant projection
  therefore has loss one and zero gradient. Choose a noncollapsed start.
- An observation outside every original neighborhood receives zero
  gradient and stays at its initial position. A larger k may include
  more observations and changes the objective. Check neighbor retention
  at a common cutoff when comparing different k values.
- To avoid amplifying roundoff at a perfect fit, `optimize()` leaves the
  start unchanged if its score is at most (32 × machine epsilon)²
  in the training dtype.
  In this case every history entry repeats the initial score.

## Can a perfect fit hide lost neighbors?

Yes. Imagine a grid where the nearest neighbors lie along rows. Compress
the vertical axis until the nearest neighbors lie along columns. Each
original row moves by a single translation, so centering removes its
entire displacement.

On a 21 × 21 grid with k = 20, all 8,820 directed neighbor relationships
change. Every local residual is exactly zero. The signed
[Topographic Product](topographic-product.md) is also zero at every cutoff
on these coordinates. To check neighbor identity, also compare the two sets
of neighbor IDs, for example with [LCMC](local-continuity-meta-criteria.md).

## Verification

The Lean proof covers this grid construction for every k ≥ 2 on a
tie-free grid of side k + 1. Both NumPy entry points are checked on grids
with 9, 25 and 441 observations. The independent numerical calculation
uses the sum of singular values to obtain the minimum residual without
constructing a rotation. Three line examples also have analytical targets.

The [verification table](../correctness/index.md#measures) reports the
measured error for the fixed examples. See `verification/results/proc.json`
in the source checkout for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/37af8a1ef5ed94d49225c6ef78c45b0b9a865a8d/src/zadu/measures/procrustes.py)

## References

- [Yair Goldberg, Ya’acov Ritov (2009). Local procrustes for manifold embedding: a measure of embedding quality and embedding algorithms](https://doi.org/10.1007/s10994-009-5107-9). Section 3, equations (1), (3) and (4), local orthogonal fit.
