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

## Verification

The verifier reconstructs seeded draws with a separate class sampler and uses the
cosine law on edge lengths. A three-point layout fixes the angle regardless of the
order of the endpoints.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/cadi.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/class_angular_distortion_index.py)

## References

- [Kaviru Gunaratne, Stephen Kobourov, Jacob Miller (2026). Class Angular Distortion Index for Dimensionality Reduction](https://doi.org/10.1111/cgf.70465). Section 3, pp. 3–4, angular distortion and sampling.
