# Gap Index

Gap Index quantifies how strongly empty triangular regions in a 2D projection
are deformed relative to the corresponding regions in the original space.
Triangle areas are normalized to sum to 1 separately in each space. A score of
0 means those relative areas match. A uniform enlargement alone does not
increase the score. With positive projected triangle areas, the exact score is at least 0 and strictly below 1.

The metric was introduced by **Jaume Ros, Alessio Arleo, and Fernando
Paulovich** in
[*Measuring Distortion in the Empty Regions of Dimensionality Reduction
Scatterplots with the Gap Index*](https://arxiv.org/abs/2607.28324).

## Standard ZADU interface

Use a seeded Swiss roll with distinct rows. The projection uses the roll
parameter and the height of each observation.

```python
import numpy as np
from sklearn.datasets import make_swiss_roll
from zadu import ZADU

original, t = make_swiss_roll(n_samples=150, random_state=42)
projection = np.column_stack((t, original[:, 1]))

specs = [{"id": "gi", "params": {"metric": "euclidean", "denominator_floor": 0.0}}]
score = ZADU(specs, original).measure(projection)[0]["gap_index"]
```

ZADU 0.6.0 requires a two-column projection with distinct
rows and at least three non-collinear points. The projected Delaunay
triangulation defines the regions. Both spaces need positive total area.
An individual triangle can have zero area in the original space.

## Distance choices

`metric` controls distances in the original space. Use `"euclidean"`
by default, a SciPy distance name such as `"cityblock"`, or a callable
that takes two rows and returns a finite nonnegative distance.
For `"precomputed"`, supply a finite symmetric nonnegative `(n, n)`
matrix with an exactly zero diagonal. Each triangle used in the score
must satisfy the triangle inequality. The projection always uses
Euclidean geometry.

```python
from scipy.spatial.distance import pdist, squareform
from zadu.measures import gap_index

distances = squareform(pdist(original))
matrix_score = gap_index.gap_index(distances, projection, metric="precomputed")
assert np.isclose(matrix_score, score, rtol=0, atol=1e-12)
```

## Definition

For each projected Delaunay triangle use the same three row IDs in the
original space. Divide each area by the sum of the areas on its own side.
Let p and q denote the original and projected shares and let w = max(p, q).

For a finite nonnegative `denominator_floor` f, compute

    D = (q − p) / max(w, f)
    GI = Σ w |D| / Σ w.

Set D to zero if the denominator is zero. The default f = 0 follows
the paper. Setting f = 10⁻⁶ restores the deformation denominator from
0.5.4. This option leaves the triangulation, area calculation and weights
unchanged. For example, a triangle with p = 0 and q = 10⁻⁸ has D = 1
by default and D = 0.01 with that floor. Its weight is 10⁻⁸ in both cases.

## How triangles are matched

The implementation sorts projected points by (x, y), checks the boundary
and orientation of a candidate triangulation and uses a convex hull sweep
if needed. An [error bound](../performance/cpu.md#class-pairs-and-regional-geometry)
certifies clear outside-circle decisions. All remaining interior edges
use exact integer tests on the stored coordinates. On an empty circle with four or more points, the
lexicographically first point connects to every other vertex of the
polygon. This makes the choice independent of input row order. The result
uses the original row indices and includes every projected point.

Projected areas use determinants. Original Euclidean areas use Gram
determinants, with integer arithmetic before taking square roots. Supplied
lengths use a factored Heron formula. The implementation allows a triangle
inequality shortfall of up to 32 times binary64 machine epsilon times the
longest side, treating such a triangle as flat. Rounding distances before
supplying them can change the area of a nearly flat triangle.

## Sensitivity to the diagonal

Moving one point can change the Delaunay diagonal and the triangles
used for both sets of areas. For any target score r in [0, 1), four
rows suffice to move the score from 0 to r with an arbitrarily small
change to one projected coordinate. The original stays fixed for that
target. Both projections have unique diagonals.

For example, set c = 96,200,001 and divide every coordinate below by c.
Move only point C between the two projections.

| Row | Original | First projection | Second projection |
| --- | --- | --- | --- |
| A | (0, 0) | (0, 0) | (0, 0) |
| B | (c − 100000, c) | (100000, 3100000) | (100000, 3100000) |
| C | (c, 0) | (c − 2, 0) | (c, 0) |
| D | (c − 100000, −c) | (100000, −3100000) | (100000, −3100000) |

The displacement is about 2.08 × 10⁻⁸. The first projection selects AC
and gives two equal shares in each space. The second selects BD and
reverses the large and small shares. GI rises from 0 to about 0.998959.
When comparing nearly identical projections, check whether their
triangle IDs changed. Near a tie, finite precision can also affect the
selected diagonal.

## Range and area shares

Let V = Σ |q − p| / 2 be the total variation distance between the
matched area distributions. With the default denominator, GI equals
2V / (1 + V). A positive floor can reduce this value.

For any nonnegative floor, let a be the smallest projected area share. If a > 0
and the original total area is positive, the following bound holds

    0 ≤ GI ≤ 2(1 − a) / (2 − a) < 1.

For example, if every projected triangle covers at least a quarter of
the area, GI cannot exceed 6/7. This bound is attained with two faces
whose original shares are (1, 0) and projected shares are (1/4, 3/4).
For floors up to 1/2, including both settings above, the exact scores
across valid layouts fill [0, 1).

## Regional details

Use the direct `compute()` function to obtain the triangulation and its
per-region values:

```python
from zadu.measures import gap_index

result = gap_index.compute(original, projection)

print(result.score)
print(result.triangles)
print(result.deformations)
print(result.original_relative_areas)
print(result.embedded_relative_areas)
```

`triangles` has shape `(m, 3)` and contains sample indices. Each of the other
regional arrays has length `m`. Positive `deformations` indicate a larger
relative triangle area in the projection. Negative values indicate a smaller
one. The global score combines their absolute magnitudes with area weights.

`measure()` returns the scalar score dictionary. `compute()` returns these
regional arrays as well. `return_local=True` on the runner does not expose them.

## Training with PyTorch

Use a single `gi` specification and a two-column embedding. Both objectives
minimize distortion. They rebuild the projected Delaunay triangulation
on every forward pass. Evaluation with `measure()` always uses the original
Gap Index.

```python
import torch

runner = ZADU([{"id": "gi"}], original)
y = torch.tensor(projection, dtype=torch.float64, requires_grad=True)
loss = runner.loss(y)  # objective="fixed"
loss.backward()

best, history = runner.optimize(
    init=projection, objective="soft", temperature=0.05,
    lr=0.03 * projection.std(), steps=100, return_history=True,
)
step = int(np.argmin(history["gap_index"]))
assert runner.measure(best)[0]["gap_index"] == history["gap_index"][step]
```

- **Fixed** uses the exact score and differentiates the projected
  determinants and area normalization with the current face IDs held
  fixed for that backward pass. Use this default without a temperature.
  A change of diagonal can cause a jump in the next score.
- **Soft** adds both alternative triangles of each flippable convex
  quadrilateral to the current faces and removes duplicates. For each
  candidate, let c be its circumcenter, r its radius, d the distance from
  c to the nearest point outside its three vertex IDs, and L the RMS of
  its three edge lengths. Its inclusion weight is
  `s = sigmoid((d − r) / (temperature × L))`. The default temperature
  is 0.05. With only three points the single face has weight one.

Multiply each face area in **both** spaces by the same s, then normalize
the two sets of areas separately and apply the GI formula above, including
`denominator_floor`. Gradients pass through the weights in both sums.
The original metric must supply valid triangle lengths for every candidate.
These weights can describe overlapping faces. They do not form a distribution
over triangulations. This adaptation of the inclusion-score idea in
[Rakotosaona et al. (2021)](https://doi.org/10.1145/3478513.3480554)
uses normalized empty-circle clearance and a local candidate set.
It differs from their reduced Voronoi cell construction.

For a fixed configuration with strict empty-circle decisions, decreasing
temperature toward zero recovers the hard face selection in exact arithmetic.
At an empty-circle tie the soft weight is one half. Candidate changes can
still introduce jumps, and nearest-point switches and absolute values can
produce kinks. Geometry runs on CPU in float64. Very thin triangles may
exceed the precision available for derivatives.

For either objective, `optimize()` returns the **earliest lowest exact GI**
among the initial embedding and all Adam updates. History includes all
`steps + 1` entries. The last entry describes the final trial, which may
differ from the returned embedding. Compare `history["loss"]` with
`history["gap_index"]` to see when the surrogate and exact score disagree.
Check neighborhood quality separately if the application requires it.

## Verification

Run `python -m verification.lean_gi` to audit the diagonal change and
range proofs and replay the integer-coordinate examples. The proofs
use exact arithmetic. The checks below cover selected floating-point
inputs.

The [verification results](../correctness/index.md#measures) include
independent empty-circle tests and area calculations using determinants.
The checks cover the scalar and the row triples, area shares and signed
deformations from `compute()`. See the [original equations (1)–(4)](https://arxiv.org/pdf/2607.28324v1#page=4)
and the [Python implementation](https://github.com/hj-n/zadu/blob/77d933964195fc93abc03bd0c05cb8b8dcb7bebf/src/zadu/measures/gap_index.py).

## Provenance

ZADU adapted the authors' MIT-licensed
[reference implementation](https://codeberg.org/jros/gap-index) at revision
`0a11e4887864fe5d41526d8487eea33685b8f0b4`. The port adds input validation,
regional result objects, and block processing for Euclidean and precomputed
areas. Tests compare against a pinned upstream result.

The original algorithm and implementation remain credited to Ros, Arleo, and
Paulovich. See the repository's
[third-party notice](https://github.com/hj-n/zadu/blob/master/THIRD_PARTY_NOTICES.md)
and
[retained MIT license](https://github.com/hj-n/zadu/blob/master/LICENSES/gap-index-MIT.txt).
