# Distance Consistency

Distance Consistency (DSC) measures how often an observation lies closer
to its own class centroid than to any other centroid in the projection.
The global score `distance_consistency` ranges from 0 to 1. Higher is better.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "dsc", "params": {"tie_method": "strict"}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Supply one label per row and at least two classes. Singleton classes
are allowed. The score uses only the projection and labels. The runner
also takes the original array.

## Definition

For each label c, compute the arithmetic mean μ<sub>c</sub> of all projected
rows with that label. Each observation participates in its own class mean.
Compare its squared Euclidean distances to all class means.

- `tie_method="strict"` (default) counts a success only if the observation’s
  own center is strictly closer than every rival center.
- `tie_method="first_label"` selects the first label in sorted order among
  the nearest centers, following the 0.5.4 tie rule.

Divide the number of successes by the number of observations. Each row
has equal weight. Sips et al. define the strict test in Definition 4 and
count violations in equation (3). ZADU reports the complementary success
fraction. Curved or multimodal classes can have nearby centers even when
their members occupy distinct regions.

For example, let A contain 0 and 4 and B contain 5 and 7. Their means
are 2 and 6, so the observation at 4 is equally close to both. The
strict score is 3/4. The first-label score is 1 if A sorts first and
3/4 if B sorts first.

Both modes convert coordinates to float64 before computing means.
If rounding leaves the nearest center uncertain, the implementation
compares exact fractions of those converted coordinates. This also applies
to `first_label`. The option reproduces the tie rule, and scores can
differ from 0.5.4 when floating-point rounding affected the assignment.

## How low can a two-class score go?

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

## Optimizing a projection

The optional PyTorch interface minimizes the mean soft failure rate.
It moves the class centers along with their member points.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("dsc")], original)
projection, history = runner.optimize(
    init="pca", label=labels, steps=100, temperature=0.05, return_history=True
)
scores = runner.measure(projection, label=labels)[0]
```

For trainable coordinates `y`, use
`runner.loss(y, label=labels, temperature=0.05).backward()`.
Pass at least two classes and omit `objective`. Each observation contributes
equally, including those in singleton classes.

For each projected point, let a be its squared distance to its own
centroid and b its smallest squared distance to any rival centroid.
Let s be the mean squared distance of all points to the global mean.

```text
soft failure = sigmoid((a − b) / (temperature × s))
loss = mean(soft failure)
soft_distance_consistency = 1 − loss
```

The positive temperature defaults to 0.05. Dividing by s makes the loss
invariant to uniform rescaling. Gradients include both centroids and s.
Equally close rival centroids share the derivative of the minimum.
The computation uses PyTorch on the input device. A fully collapsed
projection has zero scatter and cannot be trained with this loss.

Both tie methods give half credit to a zero margin during training,
even at very low temperatures. For the four points in the example
above, the soft score approaches 0.875. The exact strict score is
0.75. Coincident centers can leave the gradient at zero, and a very
low temperature can saturate the sigmoid even for incorrect assignments.

History includes `loss` and `soft_distance_consistency` at initialization
and after every update. Use `measure()` for the selected exact tie rule.
DSC rewards class separation. To check how much of the original
neighborhood structure remains, also evaluate [LCMC](local-continuity-meta-criteria.md).

## Verification

Lean proves the binary bound and its attainability for every pair of
positive class sizes. It also checks the six coordinates, all pair
scores, both overall scores and the two Label T&C values. See the
[proofs and reproduction steps](https://github.com/hj-n/zadu/tree/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/DSC).

Lean and a separate Python calculation compare exact centroids, successful
row IDs, overall scores and all class-pair scores on eleven integer layouts.
Both NumPy entry points check the overall scores under both tie policies.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/dsc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/e72e2add577fa36d07bbe2cfbf6bec6b66db8e59/src/zadu/measures/distance_consistency.py)

## References

- [Mike Sips, Boris Neubert, John P. Lewis, Pat Hanrahan (2009). Selecting good views of high‐dimensional data using class consistency](https://doi.org/10.1111/j.1467-8659.2009.01467.x). Section 4.1, p. 834, Definitions 4 and 5 and Figure 2.
