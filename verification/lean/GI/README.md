# Gap Index in Lean

The proofs use exact Euclidean geometry for four planar rows and exact
arithmetic on finite distributions of area shares. They cover the paper
denominator and the denominator floor of 10⁻⁶ in ZADU 0.5.4.

## P1. A small change can select a different diagonal

[GI.realize and GI.jump](Flip.lean) construct one original X for each
requested score r in [0, 1). For every δ > 0 there are two projections
Y and Z differing only in the horizontal coordinate of C, with

    0 < ‖Y − Z‖_F < δ,    GI(X,Y) = 0,    GI(X,Z) = r.

Both projections have a unique Delaunay triangulation. Choosing r above
1 − ε gives the claimed swing for every ε > 0. The construction permits
the two projections to depend on δ. It does not claim a discontinuity
at an individual projection with a strictly determined diagonal.

Write K(t,h,c) for the four points A = (0,0), B = (t,h), C = (c,0)
and D = (t,−h). Set

    t = (1 − r)/(2 − r),    u = min(δ/2, 1/4),
    h = √(t(1 − u/2 − t)),
    X = K(1 − t, 1, 1),    Y = K(t,h,1 − u),    Z = K(t,h,1).

[Geometry.lean](Geometry.lean) checks clockwise orientation for all
four triples and evaluates each translated in-circle determinant.
For ABC and ACD the determinant equals 2hc(t² + h² − ct). For ABD
and BCD it has the opposite sign. Thus exactly the two faces on AC
have empty circumcircles in Y and exactly the two faces on BD do in Z.
Neither case needs a rule for four points on a circle.

[Areas.lean](Areas.lean) uses absolute determinants on the selected row
triples. The common factor of two cancels when normalizing. On AC, both
distributions are (1/2, 1/2). On BD, the original shares are (1 − t, t)
and projected shares are (t, 1 − t). Each weight is 1 − t ≥ 1/2,
so any floor from 0 through 1/2 leaves both scores unchanged. The BD
score is (1 − 2t)/(1 − t) = r.

## P2. Total variation and sharp range

[GI.bounds](Range.lean) works for any nonempty finite set of matched
triangles with pᵢ ≥ 0, qᵢ > 0 and both sums equal to one. Let
V = Σᵢ |qᵢ − pᵢ| / 2 and a = minᵢ qᵢ. Then

    0 ≤ GI(f) ≤ GI(0) = 2V/(1 + V) ≤ 2(1 − a)/(2 − a) < 1.

The weights max(pᵢ, qᵢ) sum to 1 + V. With zero floor, the weights
cancel the regional denominators in the numerator. A positive floor
can only reduce the absolute contributions. Each overlap min(pᵢ, qᵢ)
is at least a pᵢ, so V ≤ 1 − a.

[GI.exact_range](Flip.lean) uses the four-point construction to attain
every r in [0, 1) for any floor in [0, 1/2]. [GI.sharp_bound](Flip.lean)
also attains the upper bound for every 0 < a ≤ 1/2 using two faces
with p = (1, 0) and q = (a, 1 − a). One original triangle has zero
area and the original total is positive. This establishes sharpness
given only the minimum share. When there is just one face, a = 1 and
the normalized areas agree.

## Reproduction

Run `python -m verification.lean_gi` at the repository root.
[Audit.lean](Audit.lean) checks the theorem inventory. [Check.lean](Check.lean)
uses integer in-circle tests on every triple and rational area shares to
produce the [recorded values](evidence.json). The checks cover four
pairs of projections, four minimum-share examples and a small triangle
with both `denominator_floor=0.0` and `denominator_floor=1e-6`. They compare both public APIs and
the regional results from `compute()` against the independent reference.

For the flip examples, divide the integer coordinates by c, the larger
width, to recover unit-scale coordinates. The two widths differ by 2
before rescaling. The determinant changes sign exactly halfway between
them. The [Python tests](../../test_gi.py) also compare these normalized
coordinates. Rounding coordinates near a cocircular configuration can
change the diagonal. The proof covers exact inputs. The Python tests
separately check triangulation on the stored coordinates.
