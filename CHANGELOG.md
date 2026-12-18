# Changelog

## Unreleased

See the “Migrating from 0.5.4” guide for the default changes
and the options that preserve earlier scoring conventions.

### Runner reuse

- NumPy runners support deep copying, pickling and transfer to worker processes
  before and after a measurement.
- `runner.spec_list` preserves user-supplied parameters. Creating a runner for
  another dataset recalculates automatic settings such as the SnC neighborhood
  size and the CADI triplet count.

### Computation

- **Spearman correlation keeps paired ranks together during sorting.**
  Large binary64 inputs can skip restoring projected ranks to their
  previous order. Spearman and Non-Metric Stress can also validate
  index bounds in one pass before gathering projected distances.

- **T&C, class-aware T&C and MRRE accelerate cross-space rank queries.**
  NumPy can skip distances beyond all requested rank thresholds and
  their rounding margins. The two T&C measures can also reduce a
  one-sided cutoff tie to a single division per penalty.

- **NumPy accelerates shared pair distances for correlation and Stress.**
  Large bounded integer inputs can use exact dot products within the
  existing pair working memory budget. The resulting Euclidean lengths
  preserve SciPy's pair order and are available to other measures.

- **NumPy accelerates DTM and density-based KL divergence.**
  Profiles can reuse unscaled Euclidean distances already computed for
  other measures. Large bounded integer grids can also use exact dot
  products, including under smaller memory budgets for Gaussian density.

- **Spearman correlation and Non-Metric Stress speed up pair processing.**
  Large inputs can use a shared counting sort for bounded squared-distance
  keys, a compiled gather and integer rank products. Non-Metric Stress
  accelerates primary tie handling and power-of-two scaling.

- **NumPy speeds up short Euclidean neighbor lists and shared ranks.**
  T&C, class-aware T&C and MRRE can select a stable prefix in one pass
  and count integer-distance ties in a bounded histogram. Compiled
  penalty sums apply only when no tie crosses the cutoff.

- **Label T&C reuses class centroids for binary DSC comparisons.**
  Repeated projections can also reuse original DSC and CH-A scores
  when the ordered label assignments and resolved options match.

- **Gap Index accelerates triangle processing.** It checks Delaunay
  edges in batches, resolves uncertain cases with exact integer tests
  and reuses orientation determinants as projected areas. Euclidean
  and cityblock calculations can batch exact area calculations for
  both integer and floating-point coordinates within safe bounds.

- **Spearman correlation and Non-Metric Stress accelerate in-memory
  distance ordering.** Large vectors can use a checked bucket sort with
  full-precision comparisons. Bounded integer inputs can reuse the
  exact Gram matrix calculation for temporary distance blocks.

- **T&C, class-aware T&C and MRRE accelerate cross-space ranks.**
  NumPy reuses the distance block algorithms from the neighbor search
  and can count selected ranks with Numba. T&C computes mean penalties
  directly when ties do not cross the neighborhood cutoff.

- **NumPy accelerates exact nearest-neighbor searches.** Low-dimensional
  inputs can use a tree with a checked cutoff. Higher-dimensional inputs
  can reuse symmetric distances or exact integer dot products. The
  original row index still decides exact ties.

- **DTM and density KL can share temporary Euclidean distance blocks**
  across bandwidths and masses. Chazal DTM orders only the required
  prefix for small masses. SNE and t-SNE reuse private distance storage
  during probability fitting, and t-SNE evaluates large losses in blocks.

- **Spearman correlation and Non-Metric Stress reuse the sorted pair
  distances** to compute average ranks in one pass. Compact sort keys
  are checked against the original distances. The in-memory runner also
  shares the reordered projection between these measures.

- **NumPy shares rank calculations across T&C, class-aware T&C and MRRE.**
  For narrow neighborhoods, the runner can compute just the requested ranks.
  Exact ties at the cutoff remain intact. Resource details record sharing,
  counting and fallback to full ordering.

- **Spearman and Non-Metric Stress use consistent distance precision**
  for in-memory MLX and PyTorch runs. Both spaces use the chosen
  provider even when no other measure needs the original pair distances.
  The runner can release those lengths once it has their ranks.

- **Gap Index uses the paper denominator by default.** Set
  `denominator_floor=1e-6` to reproduce the 0.5.4 denominator. The weight
  remains the larger area share. Projected rows must be distinct and span
  a plane. Exact geometric predicates retain all vertices and resolve
  empty-circle ties by coordinate order. The scalar key is `gap_index`
  and `compute()` exposes the matched triangles and signed changes.

- **Topographic Product uses log differences and compensated sums.**
  The default `k=20` requires at least 21 rows. `k=None` selects all
  `n-1` ranks. The NumPy runner shares work across cutoffs and records
  sample count, effective cutoffs and `ties="index"`. The score remains
  signed and the return key is `topographic_product`.
- **Non-Metric Stress supports both of Kruskal's tie policies.**
  The default `ties="secondary"` assigns equal fitted lengths to equal
  original distances. Use `ties="primary"` to allow different fitted
  lengths within ties. The standalone function, NumPy runner and external
  sort compare computed distances by exact equality and evaluate residuals
  directly. Both policies return `non_metric_stress`.
- **Scale-Normalized Stress evaluates the fitted residual in two passes.**
  NumPy fits one positive scale across all pairs, including coincident
  rows. Separate distance units support extreme relative scales. Both
  spaces need positive distance energy and a positive dot product.
  The output key remains `scale_normalized_stress`.
- **Normalized Stress preserves relative distance units** when rescaling
  extreme coordinates. NumPy uses each distinct row pair once and
  accumulates scaled sums of squares. A collapsed projection scores 1
  when the input has positive distance energy. The standalone function
  validates supplied matrices and rejects conflicting caches.
- **Spearman correlation now uses integer sums of centered rank products**
  in memory and on disk. Ties still receive average ranks. The NumPy
  paths rescale extreme coordinates for correlation-only distances and
  reject nonfinite or constant distances. The key remains `spearman_rho`.
- **Pearson correlation keeps its sign and pair convention.** The NumPy
  implementations now rescale before computing centered products and
  revisit coordinates when distances are nearly constant. At least
  three samples and nonconstant distances in both spaces are required.
  The score key remains `pearson_r`.
- **KL divergence now supports `method="sne"` and `method="tsne"`.**
  Both fit the input perplexity and share probabilities at the same target.
  The t-SNE option `scale="optimal"` searches over positive scales and both
  limits. The default density score keeps `sigma=0.1` and uses stable
  evaluation near zero. Supplying invalid or conflicting caches raises an error.
- **Distance-to-Measure now offers `method="chazal"` with explicit `mass`.**
  Inspect the pointwise distances and their normalized values in
  `last_run_info`. NumPy shares sorted rows across masses. The default
  `method="topoae"` keeps `sigma=0.1` and handles extreme coordinate scales.
- **CADI now samples eligible triples uniformly with 40 draws per row by
  default.** Choose `sampling="exact"` for the full mean. Both modes use
  angle zero for a zero-length ray and accept `scale="paper"` for the
  unscaled squared cosine difference. Use `sampling="legacy"` for the
  0.5.4 class selection, 10 draws per row and zero cosine convention.
- **SnC now uses ranks weighted k through 1, all sampled group pairs and
  the theoretical maximum change by default.** Choose `mode="paper"` for
  the observed scale or `mode="legacy"` for the historical scoring rules.
  The first two modes return `NaN` for directions without comparisons and
  unobserved points. Inspect `last_run_info["metrics"][i]["directions"]`
  for comparison weights and local coverage. SnC requires `2 <= k < n`
  and treats `"dbscan"` as an alias for the default `"hdbscan"`.
- **DBSCAN under `c_evm` now excludes predicted noise by default.**
  Use `noise_policy="as_cluster"` for the 0.5.4 policy. Scoring requires
  two reference classes after filtering. Inspect the retained fraction
  with `return_info=True` on the direct function or the runner's
  `last_run_info["metrics"][i]["partition"]`. Matching scalar estimator
  settings share one fit per projection.
- Euclidean DBSCAN uses coordinate differences to protect small separations
  after translation. AMI uses conditional entropies for the chance adjustment.
  AMI and NMI now accept `average_method` and V-measure accepts `beta`.

- IVM computes Silhouette from coordinate differences in row blocks.
  Caliński–Harabasz uses exact scatter ratios and rejects zero within-class
  scatter. Davies–Bouldin accepts `p` for centroid distance and `q` for
  the radius power mean, defaulting to 2 and 1. Coincident centroids
  raise `ValueError`, while distinct centers can be arbitrarily close.
  CH and DB scores that overflow float64 raise `OverflowError`.

- **Label T&C replaces CH-btw with CH-A.** Use `cvm="ch_a"` for the
  2025 adjusted Caliński–Harabasz formula with a deterministic 1/2
  baseline. The formula and numerical results change. Requests for
  `"ch_btw"` now raise a migration error. Use 0.5.4 for historical
  CH-btw runs. IVM retains the standard CH formula.
- Label T&C defaults to strict DSC accuracy on each pair of labels.
  Use `tie_method="first_label"` for the previous tie rule.
  `dsc_scale="author"` selects first-label ties and the research code’s
  2a − 1 scale. Negative results are retained on that scale.

- **Distance Consistency now requires a uniquely nearest own centroid.**
  Both `dsc` entry points default to `tie_method="strict"`. Choose
  `"first_label"` for the 0.5.4 tie rule. The comparison uses float64
  coordinates and exact fractions for ambiguous distances. Both modes
  report the fraction of successful observations.

- **Local Procrustes uses the same observations in both spaces.** The
  runner selects neighbors only in the original space and shares their
  IDs across projections. Use `2 <= k < n` and `tie_method="index"`.
  The projection can have at most as many dimensions as the input.
  Direct calls still accept a pair of neighbor tables and use the first
  `k` columns of the original table. Scores can differ from 0.5.4.

- **Neighbor Dissimilarity changes its default graph.** ND now uses
  `graph_mode="directed"` with binary edges. Choose `"undirected"` for
  the 0.5.4 union graph. Both modes support `tie_method="index"`.
  ND accumulates integer squared differences before taking the square root
  and dividing by k.
- `knn.snn` now defaults to `weighting="binary"` in both directions.
  Set `weighting="rank"` to retain the old directed helper's weights.

- Neighborhood Hit accepts `tie_method="index"` explicitly and counts
  matches in the first `k` projected neighbors. It processes labels in
  blocks and divides the total match count by `n × k` for the global score.

- LCMC now accepts `tie_method="index"` explicitly. The direct function
  and runner apply the chance correction to integer overlap counts before
  division, including for the global score. Negative scores are preserved.

- MRRE now defaults to `normalization="theoretical"`, which scales rank
  errors by the largest attainable error and gives scores in [0, 1].
  Select `normalization="paper"` for the 0.5.4 divisor and its possible
  negative scores. MRRE uses `tie_method="index"` and accepts `1 <= k < n`.

- T&C and class-aware T&C now default to `tie_method="expected"` and support
  `1 <= k <= n - 2`. Choose `tie_method="index"` to keep row ID priority
  or pass precomputed index ranks. The two measures share ranking work
  for compatible requests. Class labels filter penalties after ranking.

- Resolve metric defaults before resource planning. Explicit `k=None` selects
  automatic neighborhoods for SnC and all ranks for Topographic Product.
- Share compatible NumPy neighbor tables, build paired resources on demand,
  and report effective parameters and consumer indices.
- Refine ambiguous Euclidean neighbor comparisons on the original input
  coordinates in direct calls and the NumPy provider. Order equal distances
  by row index, including in SnC. Validate precomputed neighbor prefixes.

### Documentation

- Prove how a Delaunay diagonal change can move Gap Index from zero to
  any score below one. Give the sharp bound from the minimum area share.
- Prove the sharp CADI bound for a fixed anchor and a full target class.
  Show how the maximum depends on class size and when sampling can exceed it.
- Prove sharp sample-size bounds for three Stress scores. Show how one
  pair of one-dimensional inputs maximizes both fitted scores.
- Prove that matched Procrustes and Topographic Product can both be zero
  on the same input even when every top-k neighbor changes.
- Prove that Topographic Product can be zero at every cutoff while all
  top-k neighbors change. Include the 441-point example at the default k.
- Prove that the theoretical SNC scale bounds both global reference scores.
  Show how the observed pointwise scale can produce a negative score on five points.
- Prove the exact minimum and maximum mean Silhouette for fixed sample
  and class counts. Include one-dimensional examples attaining both bounds.
- Prove that Spearman correlation with average ranks can approach 1
  even when every nearest neighbor changes. Show examples up to 300 rows.
- Prove that Pearson correlation of pair distances can approach 1 while
  every observation changes its nearest neighbor. Include the six-point example.
- Prove the sharp two-class Distance Consistency bound. Show how preserving
  every pair score can leave Label T&C perfect while overall DSC falls to zero.
- Bound density KL using TopoAE DTM and show when their rankings differ.
  Prove the feasible perplexity range and give a six-point example with two
  local minima for the reference t-SNE scale objective.
- Prove how bandwidth and mass bound the two DTM scores. Include a
  projection of a regular tetrahedron where the scores reach opposite
  extremes and explain which method is available in 0.5.4.
- Prove joint bounds for Label Trustworthiness and Continuity when class-pair
  scores lie in [0, 1]. Show how the number of classes limits the larger score.
- Prove how class-aware scores recover ordinary T&C and when both
  class-aware scores equal one. Include a tie-free example where every
  nearest neighbor changes and Neighborhood Hit rises from zero to one.
- Prove Neighbor Dissimilarity bounds, the exact maximum at `k=1` and
  the effect of independent copies on the score in both graph modes.
- Prove what a zero Neighbor Dissimilarity score means. Include a tie-free
  example in which every nearest neighbor changes and the score is zero.
- Add Lean proofs of Neighborhood Hit bounds, extreme scores, the expected
  score under label permutations and invariances. Explain how class sizes
  affect the score.
- Document the exact LCMC range for every neighborhood size and add Lean
  proofs of the chance correction, bounds, maximum and invariances.
- Correct the MRRE score range and include a reproducible negative score
  at the default neighborhood size. Add Lean proofs for the two MRRE
  normalization formulas in the verification project.
- Add Lean proofs of six T&C properties and compare exact rational targets
  with the global and pointwise results from both Python entry points.
- Document the formulas and sources for all 22 measures. Add reproducible
  checks for standalone functions, the NumPy runner and supported pointwise scores.

## 0.5.4 — 2026-09-14

### Documentation

- Correct T&C score ranges, describe MRRE's score direction, and distinguish
  projection-only label scores from comparisons between spaces.
- Add runnable introductory examples, expected output, return formats, measure
  restrictions, and an illustrated local-score example with a legend.
- Separate user workflows from provider internals and identify historical
  benchmarks by measurement date and revision.
- Clarify memory-budget scope, float32 neighbor changes, collection exceptions,
  geodesic scope, and application-owned thread settings.

### Fixed

- Select Topographic Product neighbors from the same precomputed distance
  matrices used for scoring, and reuse computed matrices in direct calls.
- Preserve CADI's angular scale invariance for very large and very small finite
  coordinates, including differences that exceed the floating-point range.
- Preserve application BLAS/OpenMP settings across interleaved streams and
  concurrent collections; diagnostics no longer claim a native thread limit.
- Retire completed embedding caches before refilling threaded stream windows
  or allocating subsequent CPU and provider-native batches.
- Retain a private, read-only original-data snapshot so caller mutations cannot
  mix stale original resources with current coordinates.
- Compute accelerator Euclidean distances from coordinate differences instead
  of subtracting squared norms. This preserves close distances under large
  translations in pair, neighbor, selected-rank and native batch execution.
- Plan Procrustes and Gap Index scratch memory using actual projection shapes,
  limit their row blocks and collection width, and reject impossible budgets
  before metric allocation. Streams containing these metrics plan sequentially.
- Cast Gap Index edge coordinates before integer subtraction can overflow.
- Avoid intermediate overflow/underflow in Pearson's normalization and refine
  nearly zero scale-normalized stress with a second bounded residual pass.
- Install pinned legacy FAISS/SNC dependencies and check baseline imports in
  release-history benchmarks; preserve environment artifacts on failure.
- Include notebooks in Black checks and align source-only version metadata.

### Added

- A fully collapsible README citation section with release-specific software
  BibTeX entries from 0.1.0 onward and cumulative authorship credit for major
  contributors.
- A release contract that requires the newest README citation to match the
  package version and prevents later entries from dropping credited authors.

## 0.5.3

### Changed

- Context7 now indexes the canonical `docs/` sources while excluding internal
  planning archives, and the public documentation consistently uses
  “projection” except for established API identifiers and publication titles.
- Removed the maintainer archive from the public documentation site.

## 0.5.2

### Added

- A searchable Material for MkDocs documentation site with task-oriented user
  guides, a complete literature-linked measure reference, generated public API
  pages, performance documentation, and maintainer guidance.
- Strict documentation CI for pull requests and master updates, plus GitHub
  Pages deployment from the immutable source tag whenever a GitHub Release is
  published.
- A three-field GitHub issue form for proposing a metric from its name, paper,
  and optional reference implementation without preparing repository files.
- A `vis` installation extra for the optional ZADUVis plotting dependency.
- A no-code metric proposal path for contributors and repository guidance for
  coding agents implementing paper- or reference-backed metrics.
- Repository-wide metric contract tests covering registry, enum, exports,
  signatures, direct-versus-scheduled score parity, and execution-DAG resource
  sharing.
- A development-only exact selected-rank oracle, isolated memory/time benchmark,
  and post-0.5.1 scaling plan for replacing persistent full inverse rankings.
- Bounded `iter_measure_many()` evaluation with lazy indexed results,
  per-result diagnostics, memory-capped concurrency, deterministic ordering,
  indexed failures, and explicit early-close cleanup.
- Opt-in exact external-memory ordering for Spearman and Non-Metric Stress,
  including deterministic sorted runs, bounded-fan-in merge, disk-backed
  tie-average ranks and PAVA, explicit RAM/disk budgets, and exception-safe
  workspace cleanup.

### Changed

- README now serves as a compact installation and quickstart entry point; the
  detailed measure, execution, backend, visualization, and contribution
  material has moved to the documentation site.
- The supported-measures table now links every metric to its primary academic
  reference, including the constituent scores exposed by validation wrappers.
- Matplotlib is no longer installed by the base `zadu` package; users of
  ZADUVis can install it with `pip install "zadu[vis]"`.
- Mixed pair-and-neighbor specifications now plan condensed, streaming, or
  external pair resources independently of their kNN resources instead of
  forcing two dense distance matrices. Strategy selection accounts for all
  coexisting resource caches before accepting a memory budget.
- Default NumPy kNN now uses exact stable float64 row blocks for direct and
  scheduled execution. This removes the implicit FAISS float32 conversion and
  the mandatory `faiss-cpu` dependency while preserving bounded scheduler
  memory and deterministic duplicate-distance ties.
- Gap Index now evaluates Euclidean and precomputed triangle edges in bounded
  vectorized blocks while preserving its scalar callable/SciPy-metric fallback,
  published triangulation, Heron validation, and upstream score parity.
- Exact external pair ordering now uses compiled binary merges instead of a
  per-record Python heap merge.
- DTM and KL density resources now fuse multiple sigma values in exact
  two-pass row blocks, avoiding transient dense distance and kernel matrices
  unless another scheduled metric already requires the distance matrix.
- Scheduled T&C, class-aware T&C, and MRRE now build exact cross-space ranks in
  bounded NumPy row blocks and retain `O(nk)` state instead of two persistent
  `n x n` inverse rankings. Run diagnostics expose block bounds, distance reuse,
  retained dtypes, and optional-provider fallback.
- MLX and PyTorch now execute the paired selected-rank resource natively with
  device-side stable sorting, inverse scatter, rank gather, and membership
  reductions. Geodesic rank resources retain an explicit NumPy fallback, and
  PyTorch planning reserves its fixed target-index transfer workspace.

### Fixed

- Rank-based metrics now honor `geodesic=True` for the registered original
  space even when no other metric requests a dense distance matrix.
- MLX CPU float64 resources now create slices, casts, and workspace views on
  the provider stream instead of inheriting the process-default GPU stream.

## 0.5.1

### Added

- Slow-reference parity tests and isolated microbenchmarks for exact NumPy metric
  kernels.
- Typed exact resource contracts, a deterministic execution planner, and a
  NumPy/FAISS resource provider.
- `ExecutionConfig` for backend, device, and memory-budget selection, plus
  `ZADU.last_run_info` for separate execution diagnostics.
- Exact condensed and memory-bounded streaming pair resources, with an isolated
  dense-versus-planned benchmark.
- Shared exact pair ordering and tie-aware rank resources for Spearman and
  Non-Metric Stress, with repeated-embedding reuse and preallocation guards.
- Exact blockwise stable-kNN and selected-distance resources for Topographic
  Product, including shared multi-`k` prefix results.
- Parameterized density, gathered-rank, and fused neighbor-statistics resources,
  with compact exact index/rank storage and explicit resource lifetimes.
- Deterministic optional `n_jobs` execution and memory-budget-aware worker
  planning for Steadiness & Cohesiveness.
- Ordered `ZADU.measure_many()` execution with shared original-space resources,
  per-embedding results, and aggregate JSON-compatible diagnostics.
- Opt-in, memory-bounded `embedding_workers` for exact repeated-embedding
  execution and indexed `EmbeddingExecutionError` failures.
- An optional, lazily imported MLX provider for memory-bounded Euclidean
  distance matrices, condensed pairs, stable full/inverse rankings, exact
  neighbor prefixes, and stable-kNN tables on Apple Silicon.
- Provider-native MLX tensor batching for equal-shaped `measure_many()` inputs,
  including memory-capped batch width and indexed batch failures.
- An optional, lazily imported PyTorch provider for exact, memory-planned
  Euclidean distance matrices, condensed pairs, stable full/inverse rankings,
  and exact stable neighbor prefixes on CPU, MPS, and CUDA.
- Provider-native PyTorch batching for equal-shaped repeated embeddings using
  batched `cdist` and stable sorting, with bounded batch width and indexed
  failures.
- A provisional `zadu.backends` entry-point contract for separately packaged
  exact providers, including an optional planner working-memory hook.
- A backend capability guide, scheduled benchmark workflow, reproducible
  release-history benchmark, and 0.5.1 acceleration report.

### Changed

- Vectorized T&C, class-aware T&C, MRRE, LCMC, and Neighborhood Hit kernels.
- Reduced Topographic Product to gathered ratios and cumulative logs, and batched
  local Procrustes alignment with bounded temporary memory.
- Metric registry cache declarations now use typed resource requirements; full
  rankings satisfy compatible kNN requests and larger `k` resources serve
  smaller prefixes.
- Stress, Scale-Normalized Stress, and Pearson now share one stable sufficient-
  statistics pass over unique off-diagonal pairs and release per-run pair
  temporaries after their final consumer.
- Spearman and Non-Metric Stress now share compact condensed distances and one
  reusable original-space pair order instead of requiring two persistent dense
  distance matrices.
- Topographic Product now retains only `O(nk)` neighbor tables and computes its
  selected distances in bounded row blocks instead of caching two `n x n`
  distance matrices.
- Steadiness & Cohesiveness reuses planned kNN tables, keeps its full weighted-SNN
  graphs sparse, batches cluster-pair reductions, and preserves fixed-seed
  single/multi-worker global and local results.
- Repeated embeddings now use one exact maximum-`k` plan and are prevalidated as
  a collection before sequential memory-bounded execution begins.
- Parallel repeated-embedding runs share frozen original resources, isolate
  mutable per-embedding caches, limit native inner threads, and automatically
  fall back for unsafe random-state configurations.
- Explicit MLX device and dtype selection now preserves the NumPy default,
  forbids silent precision downgrade, records cold/warm/transfer timings, and
  falls back to NumPy/SciPy/FAISS per unsupported resource.
- MLX distance outputs are reused through unified-memory views by dependent
  rankings; embedded workspaces are invalidated between runs, and neighbor
  diagnostics expose stable tie handling, self exclusion, block bounds, and
  zero-copy boundaries.
- On MLX, `embedding_workers` now requests a native tensor batch width rather
  than Python threads; incompatible shapes or plans fall back sequentially with
  the reason recorded in collection diagnostics.
- On PyTorch, `embedding_workers` likewise requests a native tensor batch width;
  unsupported shapes and memory-constrained plans preserve ordered sequential
  execution with an explicit diagnostic reason.

## 0.5.0

### Added

- Gap Index with upstream-reference tests and full third-party attribution.
- An explicit metric registry for scheduling, parameter validation, and lazy metric imports.
- Shared validation for array shape, finiteness, labels, neighbor counts, and undefined degenerate inputs.
- Reproducible `random_state` support for Steadiness & Cohesiveness.
- Python 3.10–3.14, formatting, lint, coverage, distribution, and license checks in CI.

### Fixed

- Mixed-`k` specifications now retain enough neighbors for every metric.
- CADI no longer loops forever when only one class can supply its paired samples.
- Topographic Product includes the first neighbor for `k=1`.
- Duplicate points can no longer leave the query point in its own k-nearest-neighbor list.
- Distance Consistency supports arbitrary numeric and string class labels.
- Trustworthiness normalizations reject unsupported `k >= n / 2` values.
- SNC now honors `k`, optional precomputed neighbors, and its documented randomness control.
- Pearson and Spearman distance correlations exclude the diagonal.
- KMeans external validation infers the number of target classes by default.
- Undefined constant-distance and single-class cases raise clear errors instead of returning non-finite values.
- Geodesic distance clamps floating-point roundoff before `acos`.
- CheckViz maps Voronoi regions through `point_region`; Reliability Map avoids duplicate mutual edges.

### Changed

- Packaging now uses PEP 621 metadata from `pyproject.toml`.
- Metric results returned through `ZADU` contain standard Python scalars.
- LCMC documentation reports its adjusted theoretical range and optimum.
