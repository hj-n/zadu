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

## How low can a two-class score go?

The strict test in Sips et al., Definition 4, requires the own center
to be strictly closer than every rival. Equation (3) counts the fraction
that fail. The 2.0 reference reports the complementary success fraction.
The 0.5.4 convention gives a tied observation to the first sorted label.

For two nonempty classes with **distinct centers** and N observations,
the strict success fraction satisfies

```text
2/N ≤ DSC ≤ 1.
```

Each class has at least one observation closer to its own center.
To see why, add up the squared distances to the rival center and subtract
the sum of squared distances to the own center. The difference equals
the class size times the squared distance between the centers. Since the
difference is positive, at least one observation must contribute a
positive term.

The bound is attainable. Place one class at (−6, 1, 2) and the other
at (−2, −1, 6) on a line. Their means are −1 and 1. Only −6 and 6 pass,
so DSC is 2/6. With n points in each class, the minimum is 1/n, which
can be arbitrarily small even without ties. If both centers coincide,
strict DSC is zero.

## What pairwise scores miss

[Label T&C](label-trustworthiness-and-continuity.md) evaluates each
class pair separately. The following six observations show why even
perfect preservation of every pair score can leave the overall DSC
much lower. Each class has the same center before and after projection.
No observation has a distance tie.

| Class | Input points | Projected points | Center in both spaces |
| --- | --- | --- | --- |
| A | (2, 3), (−2, −3) | (2, −2), (−2, 2) | (0, 0) |
| B | (−2, 0), (6, 0) | (5, 6), (−1, −6) | (2, 0) |
| C | (0, −2), (0, 6) | (6, 5), (−6, −1) | (0, 2) |

For each input class, one point has its own center closest and the other
has it farthest away. After projection, every point ranks its own center
second. Each pair still has two successes out of four.

| Classes considered | Input DSC | Projected DSC |
| --- | ---: | ---: |
| A and B | 1/2 | 1/2 |
| A and C | 1/2 | 1/2 |
| B and C | 1/2 | 1/2 |
| **All three** | **1/2** | **0** |

Both Label Trustworthiness and Label Continuity equal 1 because all
three pair scores remain unchanged. The overall DSC counts only points
that beat both rivals at once.

## Verification

Lean proves the binary bound and its attainability for every pair of
positive class sizes. It also checks the six coordinates, all pair
scores, both overall scores and the two Label T&C values. See the
[proofs and reproduction steps](https://github.com/hj-n/zadu/tree/codex/tnc-verification/verification/lean/DSC).

The reference builds centroids from grouped coordinates, computes each Euclidean
distance and counts matching assignments. The fixtures exercise several class
sizes and overlapping groups.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/dsc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/distance_consistency.py)

## References

- [Mike Sips, Boris Neubert, John P. Lewis, Pat Hanrahan (2009). Selecting good views of high‐dimensional data using class consistency](https://doi.org/10.1111/j.1467-8659.2009.01467.x). Section 4.1, p. 834, Definitions 4 and 5 and Figure 2.
