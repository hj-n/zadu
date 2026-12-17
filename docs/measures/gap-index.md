# Gap Index

Gap Index quantifies how strongly empty triangular regions in a 2D projection
are deformed relative to the corresponding regions in the original space.
Triangle areas are normalized to sum to 1 separately in each space. A score of
0 means those relative areas match; a uniform enlargement alone does not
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

specs = [{"id": "gi", "params": {"metric": "euclidean"}}]
score = ZADU(specs, original).measure(projection)[0]["gap_index"]
```

The projection must have exactly two columns and contain at least three
non-collinear points. Its Delaunay triangulation defines the regions.

## Distance choices

`metric` may be:

- `"euclidean"` for the optimized coordinate path;
- the name of a SciPy distance function such as `"cityblock"`;
- a callable accepting two original-space rows; or
- `"precomputed"` when `original` is a finite, symmetric, non-negative
  `(n, n)` distance matrix with a zero diagonal.

The projection-space triangle edges are always Euclidean, matching the published
formulation.

```python
from scipy.spatial.distance import pdist, squareform
from zadu.measures import gap_index

distances = squareform(pdist(original))
score = gap_index.gap_index(distances, projection, metric="precomputed")
```

## Definition

For each projected Delaunay triangle use the same three row IDs in the
original space. Divide each area by the sum of the areas on its own side.
Let p and q denote the original and projected shares and let w = max(p, q).

The signed deformation in 0.5.4 is (q − p) / max(w, 10⁻⁶).
Multiply its absolute value by w, sum over triangles and divide by the
sum of w. This gives greater influence to gaps with a large share in
either space. A shear of a plane can preserve all area shares while
changing the shapes of the triangles.

Use distinct projected coordinates in general position. Coincident points
may be omitted from the triangulation. Four points on one empty circle
can admit more than one diagonal.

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
matched area distributions. With the paper denominator, GI equals
2V / (1 + V). The denominator floor in 0.5.4 can reduce this value.

For either rule, let a be the smallest projected area share. If a > 0
and the original total area is positive, the sharp bound is

    0 ≤ GI ≤ 2(1 − a) / (2 − a) < 1.

For example, if every projected triangle covers at least a quarter of
the area, GI cannot exceed 6/7. This bound is attained with two faces
whose original shares are (1, 0) and projected shares are (1/4, 3/4).
Across all valid layouts, the exact scores fill [0, 1).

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
relative triangle area in the projection; negative values indicate a smaller
one. The global score combines their absolute magnitudes with area weights.

`measure()` returns the scalar score dictionary. `compute()` returns these
regional arrays as well; `return_local=True` on the runner does not expose them.

## Verification

Run `python -m verification.lean_gi` to audit the diagonal change and
range proofs and replay the integer-coordinate examples. The proofs
use exact arithmetic. The checks below cover selected floating-point
inputs.

The [verification results](../correctness/index.md#measures) include
independent empty-circle tests and area calculations using determinants.
The checks cover the scalar and the row triples, area shares and signed
deformations from `compute()`. See the [original equations (1)–(4)](https://arxiv.org/pdf/2607.28324v1#page=4)
and the [Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/gap_index.py).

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
