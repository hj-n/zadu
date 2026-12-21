# Class-Aware Trustworthiness and Continuity

Class-aware T&C measures two changes in local class structure. One brings
different classes together. The other separates members of the same class.

`ca_trustworthiness` penalizes newly close neighbors from other classes. `ca_continuity` penalizes lost neighbors of the same class. Both range from 0 to 1, with 1 best. Neighbor changes outside these two categories carry no penalty. Use at least two classes.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "ca_tnc", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Use an integer `1 <= k <= n - 2`. The default `k=20` requires at least
22 rows. Each row excludes itself. Supply one label per row, with at
least two distinct classes.

By default, `tie_method="expected"` averages penalties over shared
uniform priorities as in [ordinary T&C](trustworthiness-continuity.md#ties).
For each anchor, both spaces use the same order to resolve ties.
Every candidate participates in the ordering, including candidates whose
labels will exclude them from the penalty. The result is deterministic.

For the row ID priority used in 0.5.4, set `tie_method="index"` in
`params` or in the standalone `measure` call. This option is required
when passing precomputed index ranks. Changing the row order can change
index-based scores when distances tie.

Set `return_local=True` on the runner for `local_ca_trustworthiness` and `local_ca_continuity`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

Construct the two top-k sets and ranks as in
[T&C](trustworthiness-continuity.md#definition). Select neighbors across all
classes before applying the label filters.

For each anchor, sum original rank minus k over gained neighbors with a different
label. Separately sum projected rank minus k over lost neighbors with the same
label. Convert each penalty P to a row score 1 − P/b using the same divisor
as ordinary T&C, with n equal to the total number of rows.

| Neighborhood | Maximum unfiltered penalty b |
| --- | --- |
| 2k < n | k(2n − 3k − 1)/2 |
| 2k ≥ n | (n − k)(n − k − 1)/2 |

Average each direction over the chosen priorities and then over rows.
For example, with original coordinates (0, 1, 3, 7, 15, 31), projected
coordinates (0, 3, 7, 15, 31, 1), labels (A, A, A, B, B, B) and k = 4,
the divisor is 1. The two scores are 1/3 and 2/3.

## What a perfect score means

Both scores equal 1 exactly when every gained neighbor has the anchor's
label and every lost neighbor has a different label, for every priority order
in use. This includes the case where no neighbors change.

For example, take k = 1 and labels (0, 1, 0, 1). Start with the four
corners (0, 0), (1, 0), (1, 2), (0, 2) in row order. Swap the positions
of rows 1 and 2, keeping each row's label fixed. Every point loses a
different-class neighbor and gains a same-class neighbor. No distances
to other points tie at any anchor.

| Measure | Original to projection | Projection to original |
| --- | ---: | ---: |
| Ordinary T, C | 0, 0 | 0, 0 |
| Class-aware T, C | 1, 1 | 0, 0 |
| Neighborhood Hit change | +1 | −1 |
| Fraction of neighbors retained | 0 | 0 |

## Optimizing a projection

The optional PyTorch interface uses fixed labels with at least two
classes. Choose an objective as for [ordinary T&C](trustworthiness-continuity.md#optimizing-a-projection).

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("ca_tnc", k=10)], original)
projection, history = runner.optimize(
    init="pca", label=labels, objective="mean", temperature=0.05,
    steps=100, return_history=True
)
scores = runner.measure(projection, label=labels)[0]
```

For a trainable float32 or float64 PyTorch coordinate tensor `y`, call
`runner.loss(y, label=labels, objective="mean", temperature=0.05).backward()`.
Both methods accept the same objectives and positive temperature, which
defaults to 0.05 in row RMS units.

| Objective | Penalty | History score |
| --- | --- | --- |
| `"trustworthiness"` | Newly close neighbors of another class | `soft_ca_trustworthiness` |
| `"continuity"` | Lost original neighbors of the same class | `soft_ca_continuity` |
| `"mean"` (default) | Arithmetic mean of the two losses | Both scores |

Exclude the anchor and compute the [soft memberships and ranks](trustworthiness-continuity.md#what-the-loss-computes)
over **all** remaining observations. For each candidate j, let a[j] and
r[j] denote its projected soft membership and rank. Let P[j] and W[j]
be its original positive rank excess and original top-k membership.
The row losses use the same divisor b as exact T&C.

```text
CA-T loss = sum over different-label j of a[j] P[j] / b
CA-C loss = sum over same-label j of W[j] max(r[j] − k, 0) / b
```

A different-class point can push a same-class neighbor down the ranking
and therefore affect the CA-C gradient. A singleton class contributes
zero to its own CA-C row. The original ranks are cached independently of
the labels. Training averages row losses and records `loss` and the selected
soft scores at initialization and after each update.

Original ties use the specified policy. Projected ties receive symmetric
soft weights. With distinct projected distances the low-temperature
limit recovers the exact penalties. At projected ties the surrogate can
differ from exact shared priorities. Use `measure()` for evaluation.
Check class agreement and within-class neighborhood preservation separately.

As in ordinary T&C, a fully collapsed projection has no RMS scale.
First derivatives are computed on CPU in float64, including for tensors
copied from accelerators. CA-T stores a quadratic penalty table. CA-C
alone stores the original neighborhood prefix including boundary ties.

## Verification

Lean proves two properties for 1 ≤ k ≤ n − 2 with the full
[T&C row bound](trustworthiness-continuity.md#definition).

**P1. Ordinary T&C from the two directions.** Write A for class-aware
trustworthiness and B for class-aware continuity. At each anchor,
different-class and same-class gains partition the ordinary T penalty.
The latter are same-class losses in the reverse direction. Thus

- T(X,Y) = A(X,Y) + B(Y,X) − 1
- C(X,Y) = B(X,Y) + A(Y,X) − 1

Consequently T ≤ A ≤ 1 and C ≤ B ≤ 1 for the same rankings.

**P2. Joint perfection and Neighborhood Hit.** Let Q be the mean
fraction of neighbors retained, equal to [LCMC](local-continuity-meta-criteria.md)
+ k/(n − 1). Each replacement can add at most one same-class neighbor.
The increase in [Neighborhood Hit](neighborhood-hit.md) satisfies
NH(Y) − NH(X) ≤ 1 − Q. Equality holds exactly when A = B = 1.

Every term must use the same resolved rankings. For the default
`expected` policy, both spaces share a priority order. Average NH and Q
over those same orders. Standalone NH and LCMC use row-index priority
and can give different results on tied inputs.

Run `python -m verification.lean_ca_tnc` to audit the proofs and compare
exact rational values with both global scores and both pointwise arrays.
The [verification table](../correctness/index.md#measures) reports the
measured error across 11 inputs on both NumPy paths. See `verification/lean/CATNC/`
for the proofs and `verification/results/ca_tnc.json` for the tested inputs.

[Historical 0.5.4 implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/class_aware_trustworthiness_continuity.py)

## References

- [Benoît Colange, Jaakko Peltonen, Michael Aupetit, Denys Dutykh, Sylvain Lespinats (2020). Steering Distortions to Preserve Classes and Neighbors in Supervised Dimensionality Reduction](https://proceedings.neurips.cc/paper/2020/hash/99607461cdb9c26e2bd5f31b12dcf27a-Abstract.html). Section 3.3, equations (4) and (5), pp. 4–5.
- [Jarkko Venna (2007). Dimensionality Reduction for Visual Exploration of Similarity Structures](https://aaltodoc.aalto.fi/handle/123456789/2875). Section 3.3, pp. 40–41, rank-penalty bounds.
