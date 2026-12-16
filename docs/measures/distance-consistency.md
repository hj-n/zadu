# Distance Consistency

Distance Consistency asks whether the closest class centroid in the projection
belongs to the observation’s own class.

`distance_consistency` is the fraction of correct nearest-centroid assignments. It ranges from 0 to 1, with 1 best. At least two classes are required. Large classes have more influence because every row has equal weight.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "dsc"}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Supply one label per row. The score uses only the projection and labels. The runner also takes the original array.

## Definition

For each label c, compute the arithmetic mean μ<sub>c</sub> of all projected rows bearing that label. Assign each projected observation yᵢ to the class minimizing ‖yᵢ − μ<sub>c</sub>‖₂. In 0.5.4 equal minima go to the first label in sorted order.

Divide the count of assignments matching the supplied labels by the number of
observations. Each row participates in its own centroid, including a singleton.
This is an in-sample measure of centroid separation. Curved or multimodal classes
can have nearby centers even when their members occupy distinct regions.

## Verification

The reference builds centroids from grouped coordinates, computes each Euclidean
distance and counts matching assignments. The fixtures exercise several class
sizes and overlapping groups.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/dsc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/distance_consistency.py)

## References

- [Mike Sips, Boris Neubert, John P. Lewis, Pat Hanrahan (2009). Selecting good views of high‐dimensional data using class consistency](https://doi.org/10.1111/j.1467-8659.2009.01467.x). Section 4.1, p. 834, Definitions 4 and 5 and Figure 2.
