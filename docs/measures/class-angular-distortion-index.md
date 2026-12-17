# Class Angular Distortion Index

CADI asks how the apparent angular spread of one class changes when viewed from a
point in another class.

`class_angular_distortion_index` lies in [0, 1]. Lower is better. A translation, rotation or uniform change of scale preserves angles. Distance changes along the same rays may be invisible to this score.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "cadi", "params": {"random_seed": 42}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Supply one label per row.

## Definition

Choose an anchor x in one class and two distinct observations y and z in a second
class. Compute the cosine of the angle between y − x and z − x separately in the
two spaces. If either ray has zero length, 0.5.4 uses a cosine of zero.

A sampled triple contributes (cos θ<sub>X</sub> − cos θ<sub>Y</sub>)² / 4. Average over the sampled triples. Division by four places the largest possible squared change on a unit scale.

### Sampling

Select the endpoint class uniformly among classes with at least two rows. Select
the anchor class uniformly from the remaining classes. Sample one anchor and two
different endpoints uniformly within those classes. This needs at least two
classes and at least three observations.

`n_triplets=0` uses ten times the sample count. A positive integer fixes the draw count. Set `random_seed` to repeat a draw sequence. Check several seeds when differences are small.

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
eight exact examples.

The verifier reconstructs seeded draws with a separate class sampler and uses the
cosine law on edge lengths. A three-point layout fixes the angle regardless of the
order of the endpoints.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/cadi.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/class_angular_distortion_index.py)

## References

- [Kaviru Gunaratne, Stephen Kobourov, Jacob Miller (2026). Class Angular Distortion Index for Dimensionality Reduction](https://doi.org/10.1111/cgf.70465). Section 3, pp. 3–4, angular distortion and sampling.
