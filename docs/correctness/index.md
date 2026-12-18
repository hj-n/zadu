# Verification status

Each [measure guide](../measures/index.md) explains the score, cites its
sources and identifies the implementation under review. All 22 rows cover
the development implementation.

## How to read the evidence

- **Sources** records whether the definition was checked against its references.
- **Formal proof** identifies the mathematical statements checked in Lean.
  These statements cover specific properties of the formula. They do not
  certify the Python implementation. `not_run` means no proof has been checked.
- **Checks passed** counts numerical comparisons with reference calculations
  on the recorded examples. The table covers the CPU paths described below.
  See [execution backends](../backends.md) for device-specific behavior.

## Measures

Each input counts twice, once for the standalone function and once for the
NumPy runner. The maximum absolute error covers all returned global scores
and every supported pointwise value. The comparisons use float64 and zero
relative tolerance. Select a measure to see the formula and scope of its checks.

<!-- BEGIN verification -->

| Measure | Sources | Formal proof | Checks passed | Max absolute error | Tolerance |
| --- | --- | --- | ---: | ---: | ---: |
| [`tnc`](../measures/trustworthiness-continuity.md) | reviewed | `proved (P1–P6)` | 20 | 1.04e-16 | 1e-14 |
| [`mrre`](../measures/mean-relative-rank-error.md) | reviewed | `proved (P1–P5)` | 28 | 1.74e-16 | 1e-14 |
| [`lcmc`](../measures/local-continuity-meta-criteria.md) | reviewed | `proved (P1–P4)` | 22 | 2.22e-17 | 1e-14 |
| [`nh`](../measures/neighborhood-hit.md) | reviewed | `proved (P1–P4)` | 34 | 4.93e-17 | 1e-14 |
| [`ca_tnc`](../measures/class-aware-trustworthiness-continuity.md) | reviewed | `proved (P1–P2)` | 22 | 1.41e-16 | 1e-14 |
| [`l_tnc`](../measures/label-trustworthiness-and-continuity.md) | reviewed | `proved (P1)` | 60 | 4.44e-16 | 1e-12 |
| [`nd`](../measures/neighbor-dissimilarity.md) | reviewed | `proved (P1–P3)` | 32 | 2.17e-16 | 1e-14 |
| [`dtm`](../measures/distance-to-measure.md) | reviewed | `proved (P1–P2)` | 28 | 1.78e-16 | 1e-12 |
| [`kl_div`](../measures/kl-divergence.md) | reviewed | `proved (P1–P3)` | 40 | 2.84e-14 | 1e-12 |
| [`dsc`](../measures/distance-consistency.md) | reviewed | `proved (P1–P2)` | 44 | 3.7e-17 | 1e-14 |
| [`pr`](../measures/pearson-r.md) | reviewed | `proved (P2)` | 22 | 1.14e-16 | 1e-12 |
| [`srho`](../measures/spearman-rho.md) | reviewed | `proved (P1)` | 24 | 5.09e-17 | 1e-12 |
| [`ivm`](../measures/internal-validation-measure.md) | reviewed | `proved (Silhouette only)` | 50 | 1.11e-16 | 1e-12 |
| [`c_evm`](../measures/clustering-and-external-validation-measure.md) | reviewed | `not_run` | 46 | 1.11e-16 | 1e-12 |
| [`snc`](../measures/steadiness-cohesiveness.md) | reviewed | `proved (P1–P2, fixed groups)` | 16 | 2.22e-16 | 1e-12 |
| [`topo`](../measures/topographic-product.md) | reviewed | `proved (P1)` | 46 | 5.68e-14 | 1e-12 |
| [`proc`](../measures/procrustes.md) | reviewed | `proved (P1, matched IDs)` | 20 | 8.88e-16 | 1e-12 |
| [`stress`](../measures/stress.md) | reviewed | `proved (joint P1)` | 38 | 2.4e-16 | 1e-12 |
| [`sn_stress`](../measures/scale-normalized-stress.md) | reviewed | `proved (joint P1)` | 36 | 1.61e-16 | 1e-12 |
| [`nm_stress`](../measures/non-metric-stress.md) | reviewed | `proved (joint P1)` | 50 | 8.79e-17 | 1e-12 |
| [`cadi`](../measures/class-angular-distortion-index.md) | reviewed | `proved (P1, full pair mean)` | 56 | 1.67e-16 | 1e-12 |
| [`gi`](../measures/gap-index.md) | reviewed | `proved (P1–P2)` | 38 | 1.11e-16 | 1e-12 |

The largest absolute error for a Gap Index regional deformation was `1.53e-16` (tolerance `1e-12` for that case).

<!-- END verification -->

## What the checks cover

- **Neighborhoods.** The reference orders small sets of rows by distance
  and row index. T&C and CA-T&C also check shared uniform priorities.
  The reference checks both directions of paired measures separately.
- **Clustering.** External validation uses fixtures with known partitions.
  For Steadiness and Cohesiveness, the reference observes the sampled rows
  and cluster assignments and recomputes the scores from the coordinates.
  This checks scoring conditional on those samples. It leaves the sampling
  distribution and clustering algorithm unverified.
- **Randomness.** CADI replays seeded triplet draws and computes angles by
  the law of cosines. Label T&C uses deterministic class scores.
- **Gap Index.** The table reports the scalar. Additional checks match
  triangles by row IDs and compare area shares and signed deformations.
  Every regional comparison uses an absolute tolerance of `1e-12`,
  including `thin_share` with both denominator settings. See
  `verification/results/gi.json` for the errors.

These examples exercise specific parameters and small inputs. They do not
establish correctness for arbitrary data, supplied intermediates or optional
accelerators. Reference-only calculations explore additional mathematical
definitions separately and contribute no checks to the table.

## Trustworthiness and Continuity

The [T&C guide](../measures/trustworthiness-continuity.md) explains both
rank penalties. Lean proves six properties of the exact mathematical
definition for `1 ≤ k ≤ n − 2`. The proof covers both normalization regimes.

| Property | Result |
| --- | --- |
| P1. Normalization | The row divisor is positive, bounds every penalty and is attained by reversing the candidate ranks. |
| P2. Boundedness | Both local and global scores lie in [0, 1]. |
| P3. Perfect preservation | Either score equals 1 exactly when all top-k sets agree for every priority in use. |
| P4. Directional duality | Exchanging spaces swaps the two scores by definition. |
| P5. Rank invariance | Preserving the distance comparisons, including ties, preserves both scores. |
| P6. Tie handling | Shared uniform priorities give permutation-invariant global scores, preserve identical spaces and agree with row ID priority without ties. |

The current T&C check uses six inputs with `tie_method="index"` and four
with `tie_method="expected"`. They cover cutoff ties, coincident rows,
the two directions and both denominator regimes. Lean and a separate
Python calculation agree exactly on all global and pointwise fractions.
The table reports errors of the returned binary64 values against those
fractions.

Run `python -m verification.lean_tnc` with elan installed to repeat the proofs
and comparisons. See `verification/lean/README.md` in the checkout for the
theorem inventory and setup. The Lean proofs concern the mathematical
definition. The NumPy comparisons only cover the inputs tested.

## Mean Relative Rank Error

The [MRRE guide](../measures/mean-relative-rank-error.md#score-range-and-normalization)
explains the normalization choices. The five Lean properties cover the
sharp maximum error, score bounds, perfect agreement of selected ranks,
direction reversal and sensitivity to changes at earlier ranks.

For 30 observations at `k=20`, Lean proves that a specific assignment of
ranks gives `mrre_false` of approximately −0.01119 with `paper` and
exactly 0 with `theoretical`. The regression test constructs tie-free
Euclidean coordinates and checks the required ranks at every anchor.
Both development entry points check seven inputs under both divisors,
including the two-row boundary. The default is `theoretical`. Select
`paper` to use the 0.5.4 divisor.

Run `python -m verification.lean_mrre` for the proofs and exact comparisons.
The fixture is in `verification/mrre_witness.py` and the global score
certificate is in `verification/lean/MRRE/Witness.lean`.

## Local Continuity Meta-Criteria

The [LCMC guide](../measures/local-continuity-meta-criteria.md#score-range)
gives the exact range for each neighborhood size. Lean proves the zero
baseline for uniform sampling, both bounds, the condition for reaching
the maximum, and invariance under space exchange or reordering within
unchanged neighbor sets. The proof allows `k = n − 1`.
The development implementation uses `tie_method="index"`. Both Python
entry points check 11 inputs, including two orderings of a cutoff tie.

Run `python -m verification.lean_lcmc` to check the four properties
and compare the exact rational scores with both Python entry points.
See `verification/lean/LCMC/README.md` for the sampling model and the
effect of ties at the cutoff.

## Neighborhood Hit

The [NH guide](../measures/neighborhood-hit.md#class-sizes-and-chance-agreement)
explains how class sizes constrain the score. Lean proves the bounds, the
conditions for scores of zero and one, the expectation under uniform
label permutations, and invariance to class renaming, changes in the original
coordinates and rank changes that preserve neighborhood membership.
Both development entry points use `tie_method="index"` and check 17
inputs, including single-class data and a tie at the cutoff.

Run `python -m verification.lean_nh` to check the proofs and both Python
entry points. See `verification/lean/NH/README.md` for the permutation
experiment and the scope of the numerical comparisons.

## Neighbor Dissimilarity

The [ND guide](../measures/neighbor-dissimilarity.md#range-and-sample-size)
explains the general bounds, the exact one-neighbor maximum and how
replication changes the score. Lean proves these results, unboundedness
across sample sizes and the zero condition in both modes. The verifier
includes a tie-free example where every nearest neighbor changes at
zero score. Both API paths check ten undirected and six directed inputs.

Run `python -m verification.lean_nd` to check the proofs and replay the
examples. The verifier requires exact agreement on zero. For nonzero
results, it checks both the listed absolute tolerance and a two-ULP limit
at the nearest binary64 value.

## Class-Aware Trustworthiness and Continuity

The [CA-T&C guide](../measures/class-aware-trustworthiness-continuity.md#what-a-perfect-score-means)
shows a four-point example where every nearest neighbor changes,
ordinary T&C both equal zero and class-aware T&C both equal one.
Lean proves how to recover ordinary T&C from both class-aware directions
and when Neighborhood Hit increases by the full fraction of neighbors
replaced. All scores must share the same rankings.

Run `python -m verification.lean_ca_tnc` for both properties and the exact
comparisons. Both NumPy paths exercise all eleven inputs, including
coincident points, shared tie priorities and the largest valid neighborhood.

## Label Trustworthiness and Continuity

The [Label T&C guide](../measures/label-trustworthiness-and-continuity.md#joint-score-bounds)
explains how the number of class pairs limits the two scores jointly.
Lean proves the bounds assuming every pair score lies in [0, 1].
Run `python -m verification.lean_l_tnc` for the proof and 27 exact
DSC comparisons across three configurations. The author scale can give
negative pair scores, so its examples carry no joint bound. The table
includes 54 DSC calls and six CH-A calls across the two NumPy entry points.
The CH-A checks use a separate numerical reference.

## Distance-to-Measure

The [DTM guide](../measures/distance-to-measure.md#when-the-two-scores-disagree)
shows how the same projection can attain zero density L1 error and
the largest possible Chazal comparison at mass 1/2. Lean proves both
parameter-dependent bounds and the example from integer coordinates.

Run `python -m verification.lean_dtm` to check the proofs and replay
nine TopoAE and five Chazal cases. The table counts 28 calls across
the direct and NumPy paths. The reported error bounds the
distance to both ends of a rational interval containing the exact score.

## Kullback–Leibler Divergence

The [KL guide](../measures/kl-divergence.md#how-density-kl-relates-to-dtm)
gives two bounds relating density KL to TopoAE DTM. The
SNE and t-SNE results characterize feasible perplexities and exhibit
a t-SNE scale objective with at least two local minima.

Run `python -m verification.lean_kl_div` to audit all three results,
replay 20 geometry checks and compare both API paths on eight density,
two SNE and ten t-SNE cases. Seven cases exercise optimal scaling.
The scale example uses exact rational comparisons.
The proofs leave numerical optimization outside their scope.

## Distance Consistency

The [DSC guide](../measures/distance-consistency.md#how-low-can-a-two-class-score-go)
explains the sharp bound for two distinct centers. A second proof uses
six points to show that preserving every pair score can still change
the all-class score from 1/2 to 0.

Run `python -m verification.lean_dsc` to audit both proofs and compare
exact centers, successful rows and scores on 11 layouts. Both NumPy
entry points check each layout with `strict` and `first_label`, giving
44 score comparisons.

## Pearson Correlation

The [six-point example](../measures/pearson-r.md#can-every-nearest-neighbor-change)
has no preserved nearest neighbors even as the correlation approaches 1.
Lean proves this for all sufficiently large separations at any chosen
positive tolerance. Run `python -m verification.lean_pr` to audit the proof,
check the geometry of 11 inputs and compare both development paths
against rational bounds. These include the nearly constant case with
correlation −1/4.

## Spearman Rank Correlation

The [repeated triples](../measures/spearman-rho.md#can-every-nearest-neighbor-change)
have average ranks for tied distances and unique nearest neighbors.
Lean proves that the global rank correlation approaches 1 while every
nearest neighbor changes. Run `python -m verification.lean_srho` to audit
the proof and compare 12 inputs through both development NumPy entry
points. Exact signed squares preserve the sign in tolerance checks.

## Internal Validation Measure

The [Silhouette bounds](../measures/internal-validation-measure.md#how-the-number-of-classes-limits-the-mean-silhouette)
give the exact minimum and maximum of the sample mean for each valid
row and class count. Lean proves the bounds and constructs both endpoints
on a line. Run `python -m verification.lean_ivm` to audit the proof and
check twelve endpoint layouts through both APIs. The table also counts
numerical checks for all three IVM options, including the CH Table II
partition, translation cases and nondefault Davies–Bouldin exponents.

## Clustering and external validation

[External scores](../measures/clustering-and-external-validation-measure.md)
are checked against prescribed partitions, including both DBSCAN noise
policies. The reference computes chance agreement from fixed margins
and uses small label permutations for expected mutual information. The
checks include a negative AMI, a reference label of `-1`, four entropy
averages and weighted V-measure.

## Steadiness and Cohesiveness

Lean verifies the [two reference scales](../measures/steadiness-cohesiveness.md#how-the-scale-affects-the-score)
for global scores. Run `python -m verification.lean_snc` to check the bound
and evaluate the five-point example with both input orders and scales.
The 16 API checks separately replay sampled partitions under all three
modes. They check which local values are missing and compare the remaining
scores. The proof excludes walk sampling,
cluster fitting and pointwise scores.

## Topographic Product

Lean proves that [zero can coexist with disjoint neighborhoods](../measures/topographic-product.md#can-zero-hide-complete-neighbor-loss)
for every positive k. Run `python -m verification.lean_topo` to check the
proof and compare six grids through both entry points. The table also
includes 17 other examples checked with exact squared-distance order,
rational products and harmonic weights. Each example uses both APIs.

## Procrustes

Lean proves that [matched Procrustes and Topographic Product can both be zero](../measures/procrustes.md#can-a-perfect-fit-hide-lost-neighbors)
when every top-k neighbor changes. The proof uses the original IDs in
both spaces. Run `python -m verification.lean_proc` to compare both NumPy
entry points with the exact residuals on three grids and to check
Topographic Product on the same inputs.

## Stress scores

One Lean theorem covers [the three finite-sample bounds](../measures/stress.md#bounds-at-a-fixed-sample-count).
It constructs a shared maximizer for Scale-Normalized and Non-Metric
Stress and realizes every nonnegative ordinary Stress. Run
`python -m verification.lean_stress` to audit this theorem and replay
nine shared examples through both NumPy paths. The table counts these
comparisons separately for each score. Normalized Stress also has ten
independent numerical examples covering ordinary and extreme units.
Scale-Normalized Stress adds nine examples, including extreme relative
scales and a nearly proportional layout. The Non-Metric Stress proof
covers secondary ties, which share a fitted length. Its 50 numerical
comparisons include both secondary and primary ties, closely spaced
original distances and small residuals.

## Class Angular Distortion Index

The [class-size bound](../measures/class-angular-distortion-index.md#maximum-for-a-full-class)
applies to the exact mean over one target class viewed from a fixed
anchor, with nonzero displacements. Run `python -m verification.lean_cadi`
to check the proof and compare eight line layouts with both public
entry points in `sampling="exact"` mode. The table also includes seeded
draws, unequal class sizes, coincident rows and both score scales.
The class-size bound applies to the full pair mean. A sample may exceed it.

## Gap Index

Lean verifies the [effect of a diagonal change](../measures/gap-index.md#sensitivity-to-the-diagonal)
and the [sharp range](../measures/gap-index.md#range-and-area-shares).
Run `python -m verification.lean_gi` for the proofs, exact face and score
checks, and comparisons with both public entry points.

## Reproduce the checks

From the repository root with Python 3.10 or later, install the checkout and
run one measure by alias or the complete set.

```bash
python -m pip install -e .
python -m verification --metric mrre
python -m verification --all
```

Each command prints JSON with the revision, environment, targets and errors.
The source checkout includes the recorded runs in `verification/results/`
and instructions for refreshing them in `verification/README.md`.
