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

Supply one label per row. Every row participates, including rows labeled
`-1`. The score uses only the projection and labels. The runner also takes
the original array. Each request returns a single global score.

In 0.6.0, only Davies–Bouldin accepts `p` and `q`.
The following request uses Manhattan distance between centers and
the root mean square radius within each class.

```python
specs = [{"id": "ivm", "params": {"measure": "davies_bouldin", "p": 1, "q": 2}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

## Definition

| `measure` | What it compares | Direction |
| --- | --- | --- |
| `silhouette` | Within-class and nearest other-class mean distances | −1 to 1, higher is better |
| `calinski_harabasz` | Between-class and within-class scatter | Nonnegative, higher is better |
| `davies_bouldin` | Class radii relative to centroid separation | Nonnegative, lower is better |

### Silhouette

For each point let a be the mean Euclidean distance to the other members of its
own class and b the smallest mean distance to any other class. Average (b − a) /
max(a, b) across rows. A row scores zero if it is a singleton or if a = b.
The implementation takes coordinate differences directly in blocks of
rows. This preserves small separations after large translations when
the input still represents those separations.

#### Experimental PyTorch loss and refinement

Install `zadu[torch]` and select a single Silhouette specification.
Pass one fixed label per row to both `loss()` and `optimize()`.
For example, start from the quickstart projection.

```py
from zadu import ZADU, make_spec

runner = ZADU([make_spec("ivm", measure="silhouette")], original)
embedding, history = runner.optimize(
    init=projection, label=labels, steps=1000, lr=0.1, return_history=True
)
score = runner.measure(embedding, label=labels)[0]["silhouette"]
```

For trainable PyTorch coordinates `y`, call
`runner.loss(y, label=labels).backward()`. The objective is
**1 − mean Silhouette**. The two history keys are `loss` and
`silhouette`. Each includes the start and every update.
The [coordinate optimizer](stress.md#optimize-coordinates) defaults to
CPU float64. Only Silhouette supports [MPS optimization](index.md#training-devices).
The 2D CPU float64 fast path streams distances one row at a time.
The general PyTorch implementation can require quadratic pair storage.
See also [CH refinement](#experimental-ch-refinement) and
[DB refinement](#experimental-db-refinement).

Nearest rival classes with equal mean distance share the derivative
equally. When a = b > 0, the row scores zero but the gradient can be
nonzero. A singleton or a row with a = b = 0 contributes zero directly.
Other rows may still use that point as a neighbor. The selected
gradient of Euclidean distance at coincident points is zero.

**Check structure within each class.** The loss uses only the supplied
labels and projected coordinates. For classes with at least two members,
placing all members of each class at a different single location gives
Silhouette 1. This can erase the original arrangement inside every class.
Compare the original and projected neighbors within each class as well
as the overall [Trustworthiness and Continuity](trustworthiness-continuity.md).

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

The [Lean proof and constructions](https://github.com/hj-n/zadu/tree/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/IVM)
give the argument for every N and K. The proof uses a pseudometric,
which allows distinct observations at zero distance.

### Caliński–Harabasz

For g classes and n rows, sum squared distances from points to their class
centroids to get W. Sum squared distances from each class centroid to the grand
mean, weighted by class size, to get B. The variance ratio is (B / (g − 1)) / (W /
(n − g)). The implementation accumulates the scatter ratio exactly
for binary64 coordinates before conversion to a Python float. When
W = 0 the ratio is undefined and raises `ValueError`, including when
each class occupies its own single location. B = 0 with W > 0 gives zero.

For the three groups in Table II of Caliński and Harabasz (1974),
B = 21, W = 8.5 and n = 6 give (21 / 2) / (8.5 / 3) = 63 / 17.

#### Experimental CH refinement

With `zadu[torch]` installed, use one CH specification with fixed labels.

```py
from zadu import ZADU, make_spec

runner = ZADU([make_spec("ivm", measure="calinski_harabasz")], original)
embedding, history = runner.optimize(
    init=projection, label=labels, steps=1000, lr=0.1, return_history=True
)
score = runner.measure(embedding, label=labels)[0]["calinski_harabasz"]
```

For trainable PyTorch coordinates call `runner.loss(y, label=labels).backward()`.
The objective is **W / (W + B)**. With c = (n − g)/(g − 1), this equals
c/(c + CH). At fixed labels a smaller loss corresponds to a larger CH.
The scatter calculation uses linear storage in the number of coordinates.
The optimizer records `loss` and the untransformed `calinski_harabasz`
from the two scatters at the start and after every update.

If all class centers coincide and W > 0, the loss is 1 with zero
gradient. Choose another start in this case. If W = 0, CH is undefined
and training raises `ValueError`. No constant is added to W. If positive
scatter or loss underflows to zero, try float64. Near collapse, small
changes in coordinates can produce large changes in CH. Inspect the
history and check whether neighbors within each class are preserved.

### Davies–Bouldin

For class i, let μᵢ be its centroid. Compute the Euclidean radius
r = ‖y − μᵢ‖₂ of each member. The class scatter Sᵢ is the power mean of order q.
Compute it as `(sum(r**q) / class_size)**(1/q)`. For each class choose the largest
(Sᵢ + Sⱼ) / ‖μᵢ − μⱼ‖ₚ over all other classes j. Average the maxima
with equal weight per class.

- `p` is finite and at least 1. The default 2 gives Euclidean distance
  between centroids. Changing `p` leaves the individual radii Euclidean.
- `q` is finite and positive. The default 1 gives the arithmetic mean
  of the radii. For classes (0, 2, 4) and (10, 11, 12), the score is
  2/9 at `q=1` and √6/9 at `q=2`.

A singleton has zero scatter. If any two centroids coincide, the
score is undefined and raises `ValueError`. The implementation checks
centroids exactly before evaluating distances. A positive separation
remains eligible at any scale. Both CH and DB raise `OverflowError`
if the final score overflows float64.

#### Experimental DB refinement

Install `zadu[torch]` and select one DB specification. Minimize the
Davies–Bouldin score directly, with fixed labels and the same exponents
as the evaluator.

```py
from zadu import ZADU, make_spec

spec = make_spec("ivm", measure="davies_bouldin", p=2, q=1)
runner = ZADU([spec], original)
embedding, history = runner.optimize(
    init=projection, label=labels, steps=1000, lr=0.1, return_history=True
)
score = runner.measure(embedding, label=labels)[0]["davies_bouldin"]
```

For trainable coordinates `y`, call `runner.loss(y, label=labels).backward()`.
The history keys `loss` and `davies_bouldin` contain identical values.
The implementation compares all pairs of class centers. Tied worst
rivals share the gradient equally. At zero distance from a class center
the radial contribution uses a zero subgradient for q ≥ 1. A singleton
or a class with all members at one location has zero scatter and a
zero selected scatter derivative. Its center can still affect other
classes. At p = 1, equal coordinate components contribute zero to the
center-distance derivative.

For **0 < q < 1**, a point at the precise center of a class with positive
scatter gives an unbounded radial derivative. `loss()` and `optimize()`
raise `ValueError` there. The score remains available via `measure()`.
Coincident class centers invalidate all three calls. Close differences
may trigger an exact CPU check, including a device transfer. Use
float64 for numerical checks.

DB can reach zero by placing each class at a single distinct location.
Track neighborhood preservation separately when refining a projection.

## Verification

The verifier computes class means, pair distances and worst rival ratios
independently. For CH it sums squared distances over unordered pairs
and divides by group size to obtain each scatter. The checks include
Table II, translated coordinates, very close centers and changes to
the Davies–Bouldin exponents.

For Silhouette, twelve additional layouts check both endpoints against
exact rational means. A separate test checks both endpoints through
both entry points for every valid class count with 3 to 30 rows.
The formal proof covers Silhouette only.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/ivm.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/29682aaa8a5384b18f41f8a9742a7522c3a16eae/src/zadu/measures/internal_validation_measure.py)

## References

- [Peter J. Rousseeuw (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis](https://doi.org/10.1016/0377-0427%2887%2990125-7). Section 2, pp. 55–57 and p. 59.
- [T. Caliński, J Harabasz (1974). A dendrite method for cluster analysis](https://doi.org/10.1080/03610927408827101). Section 2, equations (1)–(2), pp. 8 and 10.
- [David L. Davies, Donald W. Bouldin (1979). A Cluster Separation Measure](https://doi.org/10.1109/TPAMI.1979.4766909). Definitions 4 and 5, p. 225.
