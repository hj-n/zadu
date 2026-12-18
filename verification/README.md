# Reproducing measure checks

From the repository root with Python 3.10 or later, install the checkout
and select one measure by alias or full ID, or run the entire registry.

```bash
python -m pip install -e .
python -m verification --metric mrre
python -m verification --metric mean_relative_rank_error
python -m verification --all
```

Each command prints JSON and exits unsuccessfully on a failed comparison.
Ordinary runs leave tracked files unchanged. To refresh the [README tables](../README.md), [status page](../docs/correctness/index.md)
and [recorded results](results/) from a reviewed revision, run
`python -m verification --all --record`. This writes results after every measure passes.
The original `python -m verification.tnc --record` command refreshes only
the T&C row and its files, keeping all other recorded results. To test the guides and check the recorded evidence,
install `.[dev]` and run `python -m pytest -q verification`.

To regenerate the Swiss roll figure with the development dependencies installed,
run `python -m verification.readme_figure`.

## T&C proofs

The [Lean project](lean/README.md) proves six properties of T&C. Run
`python -m verification.lean_tnc` to rebuild the proofs and compare the
exact scores. Routine Python checks use the [recorded fractions](lean/evidence.json)
and require no Lean installation.

## MRRE proofs

The [MRRE project](lean/MRRE/README.md) proves five properties. The
[30-row case](mrre_witness.py) exercises both Python entry points under
both normalizations. The published divisor gives a negative false score.
The default uses the maximum possible error and gives zero. Run `python -m verification.lean_mrre`
to rebuild and check [the exact results](lean/MRRE/evidence.json).

## LCMC proofs

The [LCMC project](lean/LCMC/README.md) proves four properties for every
valid neighborhood size. Run `python -m verification.lean_lcmc` to audit
the proofs and compare the [exact scores](lean/LCMC/evidence.json) with
both development entry points. The cases include forced overlap, the full
neighborhood and a distance tie at the cutoff.

## Neighborhood Hit proofs

The [NH project](lean/NH/README.md) proves four properties including
the expected score under uniform permutations of the labels. Run
`python -m verification.lean_nh` to audit the proofs and compare the
[exact scores](lean/NH/evidence.json) with both Python entry points
under `tie_method="index"`.

## Neighbor Dissimilarity proofs

The [ND project](lean/ND/README.md) covers fixed-size bounds and the sharp
one-neighbor maximum (P1), replication and unboundedness (P2), and the
zero condition and counterexample (P3). Run `python -m verification.lean_nd`
to audit the proofs, check the [exact squared scores](lean/ND/evidence.json)
and compare both Python paths with both graph modes. Run
`python -m verification.nd_maxima` for the separate exhaustive check up
to five observations.

## Class-Aware Trustworthiness and Continuity proofs

The [CA-T&C project](lean/CATNC/README.md) proves the ordinary T&C
decomposition and bounds (P1), then characterizes joint perfection
through label changes and Neighborhood Hit (P2). It includes a tie-free
example with ordinary scores of zero and class-aware scores of one.
Run `python -m verification.lean_ca_tnc` to audit the proofs, check
[exact results](lean/CATNC/evidence.json) and compare all eleven
inputs through both NumPy paths. Each fixture specifies its tie policy.

## Label Trustworthiness and Continuity proof

The [Label T&C project](lean/LTNC/README.md) proves the joint bounds
for bounded class-pair inputs (P1). Run `python -m verification.lean_l_tnc`
to check the [exact DSC cases](lean/LTNC/evidence.json) and compare
both NumPy entry points. The proof assumes bounded pair scores.
The author scale is checked on exact examples outside that bound.
The numerical report checks CH-A separately.

## Distance-to-Measure proofs

The [DTM project](lean/DTM/README.md) proves the bandwidth bound for
TopoAE (P1) and the mass bound for the Chazal comparison (P2). It includes
a tetrahedron whose projection scores zero under TopoAE and attains
the Chazal bound over a range of masses. Run `python -m verification.lean_dtm`
to audit the proofs and replay the [rational inputs](lean/DTM/evidence.json)
and numerical interval checks on both paths for all 14 cases.
Run `python -m pytest -q src/zadu/tests/test_dtm.py` for profile,
scale, cache and parameter tests.

## Kullback–Leibler Divergence proofs

The [KL project](lean/KL/README.md) bounds density KL using TopoAE DTM,
characterizes feasible SNE and t-SNE perplexities and proves that a t-SNE
scale objective can have two local minima. Run `python -m verification.lean_kl_div`
to audit the proofs and replay the [evidence](lean/KL/evidence.json).
All three methods run through both API paths, including optimal t-SNE scaling. Run
`python -m pytest -q verification/test_kl_div.py` for the ranking example,
limiting distributions and scale comparisons.

## Distance Consistency proofs

The [DSC project](lean/DSC/README.md) proves the sharp binary bound and
constructs six points with unchanged pair scores but lower all-class DSC.
Run `python -m verification.lean_dsc` to replay the [evidence](lean/DSC/evidence.json)
and compare both NumPy entry points under both tie policies.
Run `python -m pytest -q verification/test_dsc.py` for tie conventions,
class sizes and the Label T&C comparison.

## Pearson correlation proof

The [Pearson project](lean/PR/README.md) proves that all six nearest
neighbors can change while pairwise distance correlation approaches 1.
Run `python -m verification.lean_pr` to replay the [evidence](lean/PR/evidence.json)
and `python -m pytest -q verification/test_pr.py` to check the formula,
neighbor identities and separation boundary. The 11 inputs include a
negative correlation, a constant shift in lengths, a nonlinear change
that preserves ranks and a nearly regular simplex. Both development
paths are checked against rational bounds.

## Spearman rank correlation proof

The [Spearman project](lean/SRho/README.md) proves that global rank
correlation can approach 1 while every nearest neighbor changes.
Run `python -m verification.lean_srho` to replay the [evidence](lean/SRho/evidence.json)
and `python -m pytest -q verification/test_srho.py` to check average
ranks, signed comparisons and examples up to 300 observations.
The 12 recorded inputs include a tied example before and after a joint
row permutation. Run `python -m pytest -q src/zadu/tests/test_srho.py`
to check external sorting and integer accumulation across blocks.

## Silhouette proof

The [IVM project](lean/IVM/README.md) proves sharp bounds on the mean
Silhouette at fixed row and class counts. It constructs both endpoints
on a line. Run `python -m verification.lean_ivm` to replay the
[evidence](lean/IVM/evidence.json) and `python -m pytest -q verification/test_ivm.py`
to check both endpoints for all valid class counts up to 30 rows.
The proof applies only to the Silhouette option. The numerical checks
use a rational pairwise scatter calculation for Caliński–Harabasz and
evaluate Davies–Bouldin with both default and explicit exponents.
Each DB comparison records the effective `p` and `q`.

## Clustering and external validation

Run `python -m verification --metric c_evm` for both public paths.
The reference uses the known partitions of separated points and small
permutations for the fixed-margin AMI expectation. The cases cover all
eight keys, both DBSCAN noise policies, entropy averages and V-measure
weights. Run `python -m pytest -q src/zadu/tests/test_c_evm.py` to test
fit reuse, coverage, translated coordinates and nearly singleton partitions.

## Steadiness and Cohesiveness proofs

The [SNC project](lean/SNC/README.md) bounds both global scores with the
theoretical scale and constructs a negative example with the observed
pointwise scale. Run `python -m verification.lean_snc` to audit the
[evidence](lean/SNC/evidence.json) and `python -m pytest -q verification/test_snc.py`
to check the fixed groups, reversed inputs and positive-weight domain.
The 16 API checks replay sampled partitions in theoretical, paper and
legacy modes through both entry points. They compare missing-value masks
before checking finite local values. Run `python -m pytest -q
src/zadu/tests/test_snc_modes.py` for coverage, empty directions and
extreme distance offsets.

## Topographic Product proof

The [Topo project](lean/Topo/README.md) constructs tie-free planar grids
with disjoint top-k sets and an exact zero at every cutoff. Run
`python -m verification.lean_topo` to audit the [evidence](lean/Topo/evidence.json)
and compare six grids through both entry points. Run
`python -m pytest -q verification/test_topo.py` to exercise the default
cutoff and all cutoffs on the 16-point grid. Run
`python -m verification --metric topo` for 46 numerical comparisons.
`python -m pytest -q src/zadu/tests/test_topo.py` also exercises
`k=None`, extreme lengths, cache validation and shared cutoff results.

## Procrustes proof

The [Proc project](lean/Proc/README.md) gives tie-free grids where matched
Procrustes and Topographic Product both vanish despite disjoint top-k sets.
Run `python -m verification.lean_proc` to audit the [evidence](lean/Proc/evidence.json)
and compare both NumPy paths with the exact matched residuals. Run
`python -m pytest -q verification/test_proc.py` to check the default k,
the fit with shared IDs and all TP cutoffs on a 25-point grid.

## Joint Stress proof

The [Stress project](lean/Stress/README.md) proves the sharp extrema for
all three scores at fixed n. Run `python -m verification.lean_stress` to
audit the shared [evidence](lean/Stress/evidence.json) and compare nine
inputs across three scores and two entry points. Run
`python -m pytest -q verification/test_stress.py` to check the same
one-dimensional maximizer for every sample count from 2 through 100.
Run `python -m verification --metric stress` for all 38 Normalized Stress
comparisons and `python -m pytest -q src/zadu/tests/test_stress.py` for
the memory-limited path and very short pair lengths.
Run `python -m verification --metric sn_stress` for 36 Scale-Normalized
Stress comparisons. `python -m pytest -q src/zadu/tests/test_sn_stress.py`
also checks the sharp bound at 3,000 rows, shared pair resources and
supplied distance matrices.
Run `python -m verification --metric nm_stress` for 50 Non-Metric Stress
comparisons. `python -m pytest -q src/zadu/tests/test_nm_stress.py` checks
both tie policies, including groups split across external sort runs.
The sharp maximum in Lean applies to secondary ties.

## Reading a result

1. Open a [measure guide](../docs/measures/index.md) to identify the
   formula, parameters and output keys. The [specifications](metrics/) use
   full metric IDs. They list source locations, the released API, comparison
   tolerances and exclusions.
2. Follow the `fixtures` field to the [inputs](fixtures/). Most cases refer
   to small, fixed arrays in [datasets.json](fixtures/datasets.json).
   [T&C](fixtures/trustworthiness_continuity.json) stores coordinates and
   rational targets together.
3. The [reference calculations](reference/) use the coordinates, labels and
   case parameters without importing the ZADU implementation. The
   [adapter](checks.py) calls each standalone function and the NumPy runner,
   comparing keys, shapes, scalar scores and all available pointwise entries.
   [T&C](tnc.py) checks the Lean targets against an independent fraction-based
   calculation before comparing the public results.
4. The [results](results/) use short aliases. Each comparison records the
   case, path, target, observed scores and maximum absolute error. A check
   covers all outputs from one call. The Gap Index report also gives
   separate regional errors and tolerances.

## Scope

**Released** cases exercise the installed checkout. The tests use float64
and absolute tolerances. The fixtures cover selected parameter combinations
and small inputs. Exhaustive routines such as isotonic partition enumeration
and chance correction for adjusted mutual information are deliberately
limited to tiny examples.

For external validation the target partition is supplied with the fixture.
For Steadiness and Cohesiveness the adapter records the sampled row IDs and
partition assignments during each run. The reference recalculates similarities,
group distances, penalties and local scores conditional on these observations.
The partition count is recorded per case. Sampler and clustering correctness
are outside this comparison. Targets can depend on the installed dependencies.

**Reference only** cases exercise selected mathematical choices for the
2.0 design. They are excluded from API counts while they remain reference only.
Each specification describes the broader design scope. Only the case IDs in
`reference_only` were evaluated. Formal proof status is tracked separately.

T&C retains the original fixture profile names to preserve the evidence
digest. Its four former `reference_only` inputs now run on both APIs
with `tie_method="expected"`. The six `released` inputs use `"index"`.
The T&C reference checks `k = n / 2` and `k = n - 2`.
At most `min(k, n - 1 - k)` neighbors can be replaced. The largest possible
row penalty sums that many largest rank excesses. The expected tie rule
enumerates shared priorities of the other rows in both spaces for each
anchor. This preserves identical neighborhoods even for coincident rows.
The enumeration is limited to seven rows.

The tools and fixtures live outside the runtime package.

## CADI proof

The [CADI project](lean/CADI/README.md) proves the exact extrema of the
full pair mean at fixed target class size. Run `python -m verification.lean_cadi`
to audit [the evidence](lean/CADI/evidence.json) and replay eight line
examples through both public paths in exact mode. The numerical suite
also checks the uniform and legacy samplers, unit and paper scales,
singleton anchors and zero rays. Run `python -m pytest -q src/zadu/tests/test_cadi.py`
for seeded row IDs, generator state, numerical extremes and invalid options.

## Gap Index proofs

The [Gap Index project](lean/GI/README.md) proves the effect of a
strictly determined diagonal change and a sharp upper bound in terms
of the smallest projected area share. Run `python -m verification.lean_gi`
to rebuild the proofs and compare the [exact results](lean/GI/evidence.json)
with both public entry points for 14 cases. Run `python -m verification --metric gi`
for all 19 fixtures, including an empty-circle tie, distinct points in
close proximity and an original triangle with zero area. The checks
match row triples and compare both area shares and the signed changes.
