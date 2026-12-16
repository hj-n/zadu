# Internal Validation Measure

Evaluate a fixed labeling in the projection. Choose a statistic according to
whether you care about individual neighborhoods, overall dispersion or the most
similar rival of each group.

The `measure` argument selects one output with the same name. The default is `silhouette`. Use at least two classes and fewer classes than observations.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "ivm", "params": {"measure": "silhouette"}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Supply one label per row. The score uses only the projection and labels. The runner also takes the original array.

## Definition

| `measure` | What it compares | Direction |
| --- | --- | --- |
| `silhouette` | Within-class and nearest other-class mean distances | −1 to 1, higher is better |
| `calinski_harabasz` | Between-class and within-class scatter | Nonnegative, higher is better |
| `davies_bouldin` | Class radii relative to centroid separation | Nonnegative, lower is better |

### Silhouette

For each point let a be the mean Euclidean distance to the other members of its
own class and b the smallest mean distance to any other class. Average (b − a) /
max(a, b) across rows. A singleton or a zero denominator contributes zero.

#### How the number of classes limits the mean Silhouette

With N observations and K nonempty classes (2 ≤ K < N), the smallest
and largest possible **sample means** are

```text
h = max(0, 2K − N)
minimum = −1 + max(2, h)/N
maximum =  1 − h/N
```

These extrema allow the class sizes to vary and different rows to share
coordinates. A fixed partition or data set can have a narrower range.
Both extrema can be attained in one dimension.

| Observations | Classes | Minimum | Maximum |
| ---: | ---: | ---: | ---: |
| 10 | 2 | −0.8 | 1.0 |
| 10 | 5 | −0.8 | 1.0 |
| 10 | 6 | −0.8 | 0.8 |
| 10 | 7 | −0.6 | 0.6 |
| 10 | 8 | −0.4 | 0.4 |
| 10 | 9 | −0.2 | 0.2 |

At least h classes must be singletons. Each contributes zero. With
K = N − 1 only two rows can contribute nonzero scores, so the mean
lies between −2/N and 2/N. This matters when comparing candidate
partitions with different numbers of classes.

The lower bound also uses a geometric constraint. The sum of 1 + sᵢ
over all rows is at least 2 by the triangle inequality. For example,
with ten rows and two classes, put a singleton at 0. Place eight
members of the other class at 0 and its last member at 1. The eight
coincident members each score −1. The two remaining rows score zero,
giving the minimum of −0.8.

The [Lean proof and constructions](https://github.com/hj-n/zadu/tree/codex/tnc-verification/verification/lean/IVM)
give the argument for every N and K. The proof uses a pseudometric,
which allows distinct observations at zero distance.

### Caliński–Harabasz

For g classes and n rows, sum squared distances from points to their class
centroids to get W. Sum squared distances from each class centroid to the grand
mean, weighted by class size, to get B. The variance ratio is (B / (g − 1)) / (W /
(n − g)). Interpret this ratio on inputs with positive within-class scatter.

### Davies–Bouldin

Let Sᵢ be the mean distance to centroid i within class i. For each class choose
the largest (Sᵢ + Sⱼ) / ‖μᵢ − μⱼ‖₂ over other classes j, then average these maxima
across classes. Use distinct centroids for a well-defined ratio. Each class gets
equal weight.

## Verification

The verifier computes means, pair distances, scatters and worst rival ratios
directly. It evaluates all three options on two labeled layouts without calling
the library scoring functions.

For Silhouette, twelve additional layouts check both endpoints against
exact rational means. A separate test checks both endpoints through
both entry points for every valid class count with 3 to 30 rows.
The formal proof covers Silhouette only.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/ivm.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/internal_validation_measure.py)

## References

- [Peter J. Rousseeuw (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis](https://doi.org/10.1016/0377-0427%2887%2990125-7). Section 2, pp. 55–57 and p. 59.
- [T. Caliński, J Harabasz (1974). A dendrite method for cluster analysis](https://doi.org/10.1080/03610927408827101). Section 2, equations (1)–(2), pp. 8 and 10.
- [David L. Davies, Donald W. Bouldin (1979). A Cluster Separation Measure](https://doi.org/10.1109/TPAMI.1979.4766909). Definitions 4 and 5, p. 225.
