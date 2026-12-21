# Mean Relative Rank Error

Two projections can keep exactly the same neighbors yet disagree about which one
is closest. MRRE assigns more weight to changes near the top of each list.

Both outputs are preservation scores. Higher is better, with 1 for perfect rank agreement. Use `mrre_false` to inspect the projected list and `mrre_missing` to inspect the original list. A neighbor contributes even when it appears in both lists.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "mrre", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection)[0]
```

The default `k=20` needs at least 21 rows. Use an integer `1 <= k < n`.
Each row excludes itself. Other rows with the same coordinates remain eligible.
The only supported tie policy is `tie_method="index"`, which breaks ties by
ascending row index.

Set `return_local=True` on the runner for `local_mrre_false` and `local_mrre_missing`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

For each anchor, order the other *n* − 1 rows in each space. At position *r* of the selected list, let *s* be the same observation’s rank in the other space. Both ranks start at 1.

The row error is E = ∑<sub>r=1…k</sub> |s − r| / r. By default B is the maximum row error over all distinct opposing ranks. The paper option uses B = ∑<sub>r=1…k</sub> |n + 1 − 2r| / r. Average 1 − E/B over anchors. Selecting projected neighbors gives the false direction. Selecting original neighbors gives the missing direction.

Swapping the first two neighbors adds 1 + 1/2 to the unscaled error. The same swap farther down the list costs less.

## Score range and normalization

A value of 1 requires agreement of order as well as membership. Both the
standalone function and the runner accept these choices.

| Choice | Divisor | Score range |
| --- | --- | --- |
| `normalization="theoretical"` (default) | Largest attainable weighted error over all rank permutations | [0, 1] |
| `normalization="paper"` | Published 2007/2009 divisor used in 0.5.4 | At most 1, with negative values possible |

To reproduce the published normalization, pass the option explicitly.

```python
from zadu.measures import mean_relative_rank_error

scores = mean_relative_rank_error.measure(
    original, projection, k=10, normalization="paper"
)
```

To find the exact maximum, consider each cut `m` from 0 to `k`. The first
`m` positions receive the largest ranks in descending order (`s = n − r`).
The remaining positions receive the smallest ranks in ascending order
(`s = r − m`). Take the largest row error over these cuts. When `n=2` and
`k=1` the only rank always agrees, so the score is 1 even though the
maximum error is zero.

### A reproducible negative score

Take 30 points and the default `k=20`. In the
[verification case](../correctness/index.md#mean-relative-rank-error),
the original ranks in projected order are `29, 28, …, 18, 1, 2, …, 17`
at every anchor. The coordinates are Euclidean and all distances from each
anchor are distinct. The weighted error attains its maximum at `m=12`.

The default gives **0** for every `local_mrre_false` and the global
`mrre_false`. With `normalization="paper"`, the same error exceeds the
published divisor. Each of these scores is then `−193310915 / 17273270389`,
approximately **−0.01119**. The sign follows from the exact fractions.
ZADU preserves the negative result.

## Optimizing a projection

The optional PyTorch interface supports three MRRE objectives. Each
direction penalizes changes in the order of retained neighbors as well
as changes in membership.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("mrre", k=10)], original)
projection, history = runner.optimize(
    init="pca", objective="mean", temperature=0.05, steps=100, return_history=True
)
scores = runner.measure(projection)[0]
```

For trainable PyTorch coordinates `y`, call
`runner.loss(y, objective="mean", temperature=0.05).backward()`.
Both methods accept the same objectives and positive temperature.

| Objective | Minimized quantity | Score keys alongside `history["loss"]` |
| --- | --- | --- |
| `"false"` | Relative error in the projected list | `soft_mrre_false` |
| `"missing"` | Relative error in the original list | `soft_mrre_missing` |
| `"mean"` (default) | Arithmetic mean of the two losses | Both keys |

The history records the initial state and each update. Its scores are
one minus each normalized surrogate error. Use `measure()` for exact
evaluation. Both `normalization` settings reuse the corresponding divisor
above. The paper option permits negative scores.

### How ranks are relaxed

Each anchor excludes itself. Divide its projected distances by their
root mean square to obtain *z*. Let *s* be a candidate's original rank
with index ties, σ the logistic sigmoid and τ the temperature (default
0.05). Each original rank and each slot denominator stays fixed.

- **False.** For every slot r from 1 to k, choose a threshold so the
  membership weights A(r,j) = σ((threshold − z[j]) / τ) sum to r.
  A(0,j) is zero and A(n−1,j) is one. The difference A(r,j) − A(r−1,j)
  assigns weight to candidate j at position r. Multiply this weight by
  |s − r| / r and sum over slots and candidates. Even if the projected
  distances are nearly equal, the first slot still has denominator 1.
- **Missing.** For the candidate at original position r, compute its
  soft projected rank q = 1 + ∑ σ((z[j] − z[l]) / τ), summing over the
  other candidates l. Sum |q − r| / r over the original top k.

Divide by the row divisor and average over anchors. With two observations
the loss is zero. At other sizes a collapsed projection has no RMS scale.
The first derivative includes the moving thresholds and the RMS scale,
with zero selected at an absolute-value kink or a coincident pair.

As temperature approaches zero and projected distances are distinct,
these losses approach the hard normalized errors. Low temperatures can
saturate the gradients. Tied projected distances are treated symmetrically
in training. This can differ from exact index ordering even at tiny
temperatures. The two soft directions use different approximations and
need not agree when the spaces are swapped.

For fixed embedding width and a bounded number of threshold iterations,
one step takes O(n²k) work. False and mean cache a quadratic original rank
table. Missing alone caches only the original neighbor lists. The kernel
streams projected positions with linear scratch per CPU worker. First
derivatives use CPU float64 or a supported [MPS kernel](index.md#training-devices).

## Verification

The [verification results](../correctness/index.md#mean-relative-rank-error)
cover five Lean properties and the separate checks of global and pointwise
Python results. Run `python -m verification.lean_mrre` from a source checkout
with the Lean toolchain installed. The exact proof and reproduction steps
are in `verification/lean/MRRE/README.md`.

[0.5.4 implementation of the published normalization](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/mean_relative_rank_error.py)

## References

- [John A. Lee, Michel Verleysen (2007). Method comparisons](https://doi.org/10.1007/978-0-387-39351-3_6). Chapter 6, §6.3.1, p. 214, equations (6.3)–(6.5).
- [John A. Lee, Michel Verleysen (2009). Quality assessment of dimensionality reduction: Rank-based criteria](https://doi.org/10.1016/j.neucom.2008.12.017). Section 3, co-ranking expressions in equations (10)–(11).
