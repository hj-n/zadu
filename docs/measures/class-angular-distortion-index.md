# Class Angular Distortion Index

CADI asks how the apparent angular spread of one class changes when viewed from a
point in another class.

Lower values indicate better preservation. The default score lies in [0, 1].
The paper scale lies in [0, 4]. Translations, rotations and uniform scaling
preserve angles. Moving endpoints along the same rays can also leave the score
unchanged.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).
Supply one label per row. At least one class must contain two endpoints and
at least one row must lie outside that class.

```python
from zadu import ZADU, make_spec

specs = [make_spec("cadi", random_seed=42)]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

To evaluate the full mean in the units of the published formula, use
`sampling="exact"` and `scale="paper"` together.

```python
from zadu.measures import class_angular_distortion_index as cadi

full = cadi.measure(original, projection, labels, sampling="exact", scale="paper")
print(full["class_angular_distortion_index"])
```

## Definition

Choose an anchor i and an unordered pair of distinct rows j and k.
The endpoints must belong to the same class and the anchor must belong
to a different class. A singleton can supply the anchor.

In each space, take the cosine of the angle between the rays from i to j
and from i to k. If either ray has length zero, set the angle to zero
and its cosine to 1 in that space. The unit loss is
`(cos θX − cos θY)² / 4`. The default estimates the mean
over all eligible triples. Both spaces use the same row IDs.

### Sampling

| `sampling` | Population and evaluation | Default draws |
| --- | --- | ---: |
| `"uniform_triplets"` | Draw eligible triples uniformly with replacement | 40n |
| `"exact"` | Average over every eligible triple | No sampling |
| `"legacy"` | Reproduce the 0.5.4 sampling order and cosine convention | 10n |

For n rows, a class of size m supplies `(n − m) × m(m − 1)/2` eligible
triples. Uniform sampling chooses the endpoint class in proportion to this
count. It draws the anchor uniformly from outside that class and two
different endpoints uniformly from inside it. Each unordered pair has
two equally likely orders.

For example, classes of sizes 1, 2 and 3 supply 0, 4 and 9 triples.
The last class supplies 9/13 of all triples. In legacy mode each eligible
endpoint class has probability 1/2 in this example. Legacy mode then chooses
an anchor class uniformly from the remaining classes and samples rows
uniformly within their classes. It assigns cosine 0 to a zero-length ray.

### Parameters and units

- `n_triplets=0` selects the default count for the chosen sampler.
  A positive integer overrides it.
- `random_seed=None` creates a fresh generator. Pass an integer for repeatable
  draws or a NumPy Generator for a stream of draws. Compare projections with
  the same labels, row order and integer seed. Check several seeds when the
  differences are small.
- `sampling="exact"` requires `n_triplets=0` and `random_seed=None`.
  It uses floating-point arithmetic and can cost more than sampling.
  The implementation uses products of normalized ray matrices to sum
  pair losses without storing a list of all triples. It evaluates cosine
  blocks directly for zero rays, high feature counts and near cancellation.
- `scale="unit"` is the default. `scale="paper"` multiplies the same result
  by four and is available for uniform sampling and the full mean.
  A scaled sample is still an estimate. Legacy mode accepts only `"unit"`.

## Coordinate optimization (experimental)

Install `zadu[torch]` and use one CADI specification with fixed labels.
This updates the embedding coordinates directly. The loss is the CADI
score in the selected units. Both history arrays include the initial
score and the score after each update.

```py
from zadu import ZADU, make_spec

runner = ZADU([make_spec("cadi", random_seed=42)], original)
embedding, history = runner.optimize(
    init=projection, label=labels, steps=1000, lr=0.1, return_history=True
)
print(history["class_angular_distortion_index"][-1])
```

For a float32 or float64 PyTorch coordinate tensor `y`, use
`runner.loss(y, label=labels)` to compute a differentiable scalar.

- Sampling happens once per `optimize()` call. Every update uses the
  same triples and original cosines. A separate `loss()` call draws
  its own sample. An integer `random_seed` repeats the same draws.
  A Generator advances and `None` starts a fresh stream. The optimizer's
  `random_state` controls random coordinates only.
- Check the result on other triples too. A fixed sample can improve
  substantially more than the full mean. For small inputs, evaluate
  `sampling="exact"` with the same scale. The full differentiable
  objective computes blocks of cosine matrices and can take cubic time.
- If an evaluated projected anchor coincides with an endpoint, the
  direction has no well-defined derivative. Both `loss()` and `optimize()`
  raise `ValueError`. The scoring convention for `measure()` and the
  original-space cosine convention remain unchanged.
- Prefer at least two embedding dimensions. On a line every nonzero
  ray points left or right, so the loss is locally constant.

## Maximum for a full class

Fix one anchor and a target class with m ≥ 2 observations. Suppose no
target observation coincides with the anchor in either space. When every
unordered pair counts equally, the **largest possible mean** of the
unit losses is ⌊m²/4⌋ divided by the number of pairs, m(m − 1)/2.

| Target class size | Maximum mean |
| ---: | ---: |
| 2 | 1 |
| 3 or 4 | 2/3 |
| 5 | 3/5 |
| 10 | 5/9 |
| 100 | 50/99 |

Place every target point to the right of the anchor on a line. Move
half of them, rounding down, to the left. Only pairs on opposite sides
change their cosine from 1 to −1. This attains the maximum in the table.
Higher dimensions cannot increase it. Keeping all directions unchanged
attains the minimum of zero.

The maximum approaches 1/2 as the target class grows. It applies to
one anchor and one target class. A finite random sample can exceed
this limit if it includes a disproportionate share of opposite-side pairs.

## Verification

Lean proves the bound and both endpoints for every m in the stated
domain. Run `python -m verification.lean_cadi` to check the proof and
eight line examples against both public paths in exact mode.

For small inputs, the verifier enumerates triples or reconstructs seeded draws
from lists of eligible classes. It computes angles from edge lengths by the
cosine law. The proof covers the full pair mean for the stated domain.
Sampling and floating-point arithmetic are checked numerically.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/cadi.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/18f457aae498747cf4dab533663f857385cd878c/src/zadu/measures/class_angular_distortion_index.py)

[Sampling and full-mean calculations](https://github.com/hj-n/zadu/blob/18f457aae498747cf4dab533663f857385cd878c/src/zadu/kernels/cadi.py)

## References

- [Kaviru Gunaratne, Stephen Kobourov, Jacob Miller (2026). Class Angular Distortion Index for Dimensionality Reduction](https://doi.org/10.1111/cgf.70465). Section 3, pp. 3–4, angular distortion and sampling.
