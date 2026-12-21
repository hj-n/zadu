# Changelog

## Unreleased

- Documented training arguments, history keys and device support across
  all 20 trainable measures. Both Gap Index entry points now require a
  single objective name when supplied and reject arrays consistently.

- Accelerated two-dimensional CPU training for local Procrustes and
  DSC-based Label T&C. Repeated losses can reuse a validated label
  partition. Editing labels in place invalidates the partition.

- Parallelized distance ordering for Spearman and isotonic regression
  for non-metric stress during training. Reduced repeated scans for
  MRRE cutoffs and improved CPU memory access in ND derivatives.

- Accelerated soft neighborhood losses with a safeguarded cutoff solver
  and adaptive Metal threadgroups. CPU training reuses helper threads
  and computes two-dimensional float64 Silhouette and DSC derivatives
  with linear workspace on supported inputs.

- Reduced synchronization in individual MPS `loss()` calls. Supported
  Metal kernels return input checks and the loss together. DSC computes
  class centers and total scatter in a single launch.

- Extended Metal training to TopoAE DTM, Silhouette, DSC, sampled CADI
  and local Procrustes. Non-metric Stress keeps its isotonic fit on CPU.
  Spearman, Topographic Product, Label T&C and Gap Index support MPS
  Adam with CPU objectives and gradients.

- Added `optimize(device="mps")` for two-dimensional float32 Adam
  training on Apple GPUs. For Metal objectives it checks
  groups of updates together and re-evaluates sensitive steps from the
  last valid optimizer state. The default remains CPU float64.

- Added optional Metal kernels for two-dimensional float32 PyTorch
  `loss()` calls on MPS. They cover Stress, scale-normalized Stress,
  Pearson correlation, t-SNE KL, T&C, class-aware T&C, MRRE, LCMC,
  Neighborhood Hit and Neighbor Dissimilarity. Existing paths handle
  unsupported shapes, numerical edge cases and unavailable compilers.

- Reduced CPU training time for Neighbor Dissimilarity, Spearman
  correlation, Gap Index and Topographic Product. Gap Index checks the
  previous triangulation against the current coordinates before reusing
  input areas. Training caches stay out of serialized runners.

- Accelerated soft neighborhood training for T&C, class-aware T&C, MRRE,
  LCMC and Neighborhood Hit. The CPU kernels reuse per-worker buffers and
  solve successive MRRE cutoffs from the preceding solution. T&C keeps
  fractional boundary penalties when compressing original ranks.

- Two-dimensional CPU training can now stream projected pairs for Stress,
  scale-normalized Stress, Pearson correlation, KL divergence and both DTM
  methods. Repeated CADI calls with the same integer seed and class layout
  reuse the sampled input angles. Mutable generators still advance.

- Experimental `gi` training supports the exact current triangulation
  (`objective="fixed"`) and an inclusion-weighted surrogate
  (`objective="soft"`). Both return the earliest best exact Gap Index
  checkpoint. History records the loss and exact score for every iterate.

- Experimental `topo` training via `loss()` and `optimize()` minimizes the
  squared global Topographic Product and preserves the signed score in
  history. Projected neighbor orders are refreshed at every step.
- Corrected the NumPy Topographic Product workspace check for wide
  neighborhoods using distance tiles on high-dimensional float64 data.

- Experimental `l_tnc` training via `loss()` and `optimize()` supports
  matched soft DSC and directly differentiated CH-A. Choose either
  direction or their mean. History includes both directions.

- Experimental `dsc` training via `loss()` and `optimize()` uses the
  nearest rival centroid and a scale-invariant sigmoid margin. History
  includes `soft_distance_consistency`. Both training modes give half
  credit for ties. Exact scoring keeps the selected tie rule.

- Experimental `srho` training via `loss()` and `optimize()` uses
  original average ranks and soft ranks of every projected pair distance.
  History includes `soft_spearman_rho`. Exact scoring retains average ties.

- Experimental `ca_tnc` training via `loss()` and `optimize()` supports
  fixed labels and the same three objectives as T&C. Class filters
  apply to penalties after ranking across all classes.

- Experimental `nd` training via `loss()` and `optimize()` supports
  directed and undirected graphs. It minimizes squared soft Neighbor
  Dissimilarity with matched temperatures in both spaces. Exact ND
  continues to use binary neighborhoods and index ties.

- Experimental `nh` training via `loss()` and `optimize()` uses fixed
  labels and a soft top-k neighborhood. History includes
  `soft_neighborhood_hit`. Exact NH retains index ties.

- Experimental `lcmc` training via `loss()` and `optimize()` minimizes
  one minus soft neighborhood overlap. The `soft_lcmc` history includes
  the chance correction. Exact `measure()` scores retain index ties.

- Experimental `mrre` training via `loss()` and `optimize()` supports
  `"false"`, `"missing"` and `"mean"` objectives with fixed rank
  denominators and both existing normalization choices. T&C and MRRE
  share a soft rank kernel with a compensated summation fallback for
  large tie groups. Exact evaluation is unchanged.

- Experimental `tnc` training via `loss()` and `optimize()` supports
  `objective="trustworthiness"`, `"continuity"` or `"mean"` with a
  positive temperature. The soft histories are separate from exact
  `measure()` scores, including their projected tie semantics.
- Copy tensor initializations to CPU before casting to float64 in
  `optimize()` to preserve MPS input coordinates.

- Experimental `ZADU.loss(emb)` returns differentiable squared Normalized
  Stress for a single `stress` specification with the optional PyTorch
  dependency. `measure()` continues to return the original score.

- Experimental `ZADU.optimize()` refines a copy of supplied coordinates
  or starts from PCA or random coordinates. It minimizes squared Normalized
  Stress with CPU Adam and optionally returns per-step loss and Stress.

- `loss()` and `optimize()` also accept one `sn_stress` specification.
  The squared Scale-Normalized Stress objective differentiates through the
  global scale fit. Its history uses the score key `scale_normalized_stress`.

- The experimental `pr` objective minimizes one minus the signed Pearson
  correlation of pair distances. `optimize()` reports `pearson_r` and
  `loss` when history is requested.

- Fixed-scale t-SNE KL (`kl_div`, `method="tsne"`, `scale="none"`) now
  supports `loss()` and `optimize()`. The objective and the reported
  `kl_divergence` are both in nats. Density remains the scoring default.

- `kl_div` with `method="sne"` now supports `loss()` and `optimize()`.
  Both use the sum of conditional Gaussian KL values over all input rows,
  matching `measure()` and preserving the `kl_divergence` history key.

- The default density `kl_div` now supports `loss()` and `optimize()`.
  Gradients include the projected diameter and the normalization of all
  density shares. Tied farthest pairs split the diameter derivative equally.

- `dtm` with `method="topoae"` now supports `loss()` and `optimize()`.
  The objective is the L1 distance between density shares. Equal shares
  use a zero subgradient and the history key is `distance_to_measure`.

- `dtm` with `method="chazal"` and explicit `mass` now supports `loss()`
  and `optimize()`. The objective matches the mean absolute difference of
  normalized profiles. Tied neighbors share the remaining cutoff weight.

- Fixed-label Silhouette (`ivm`) now supports `loss()` and `optimize()`
  with `label=`. The objective is one minus mean Silhouette. The optional
  optimization history includes both `loss` and `silhouette`.

- Fixed-label Caliński–Harabasz (`ivm`, `measure="calinski_harabasz"`)
  supports `loss()` and `optimize()`. The loss is within-class scatter
  divided by total scatter. History reports the original CH score too.

- Fixed-label Davies–Bouldin (`ivm`, `measure="davies_bouldin"`) now
  supports `loss()` and `optimize()` with the original `p` and `q` options.
  The loss equals the score. Training reports singular gradients when
  `q < 1` and a member lies at the center of a class with positive scatter.

- Fixed-label CADI (`cadi`) supports direct coordinate refinement with
  `loss()` and `optimize()` for all existing sampling and scale combinations.
  Sampled optimization fixes the triples for the whole run. Differentiation
  requires nonzero projected rays for the triples in use.

- Local Procrustes (`proc`) supports first-order coordinate optimization
  with fixed original neighborhoods. QR compression preserves the local
  fits. Rows outside every neighborhood keep their initial coordinates.

- Non-Metric Stress (`nm_stress`) supports first-order coordinate
  optimization under both tie policies. The objective squares the score
  and refits the projected lengths at every step. History includes
  `loss` and the unsquared `non_metric_stress`.

## 0.6.0

ZADU keeps the 22 measure IDs and result keys from 0.5.4. Several defaults
change the meaning of a score. Review the
[migration guide](https://hyeonword.com/zadu/guides/migration/) and use one
version and one scoring convention for all projections in a comparison.

### Changes that affect existing code

- Label T&C rejects `cvm="ch_btw"`. The new CH-A option uses a different
  formula. Historical CH-btw comparisons require 0.5.4.
- Local Procrustes aligns the same row IDs in both spaces. Recompute
  comparisons that used independently selected neighborhoods.
- T&C and class-aware T&C require `k <= n - 2`. For direct calls with
  precomputed index rankings, specify `tie_method="index"`.
- Check sampling coverage before aggregating SnC scores. Check how many
  rows DBSCAN retains before comparing external validation scores.

### Neighborhoods and local geometry

- T&C and class-aware T&C now default to `tie_method="expected"` and support
  `1 <= k <= n - 2`. Choose `tie_method="index"` for row ID priority or
  when using precomputed index ranks. The two measures share ranking work
  for compatible requests. Class labels filter penalties after ranking.
- MRRE now defaults to `normalization="theoretical"`, which scales rank
  errors by the largest attainable error and gives scores in [0, 1].
  Select `normalization="paper"` for the 0.5.4 divisor and its possible
  negative scores. MRRE uses `tie_method="index"` and accepts `1 <= k < n`.
- LCMC now accepts `tie_method="index"` explicitly. The direct function
  and runner apply the chance correction to integer overlap counts before
  division, including for the global score. Negative scores are preserved.
- Neighborhood Hit accepts `tie_method="index"` explicitly and counts
  matches in the first `k` projected neighbors. It processes labels in
  blocks and divides the total match count by `n × k` for the global score.
- **Neighbor Dissimilarity changes its default graph.** ND now uses
  `graph_mode="directed"` with binary edges. Choose `"undirected"` for
  the 0.5.4 union graph. Both modes support `tie_method="index"`.
  ND accumulates integer squared differences before taking the square root
  and dividing by k.
- `knn.snn` now defaults to `weighting="binary"` in both directions.
  Set `weighting="rank"` to retain the old directed helper's weights.
- **Local Procrustes uses the same observations in both spaces.** The
  runner selects neighbors only in the original space and shares their
  IDs across projections. Use `2 <= k < n` and `tie_method="index"`.
  The projection can have at most as many dimensions as the input.
  Direct calls still accept a pair of neighbor tables and use the first
  `k` columns of the original table. Scores can differ from 0.5.4.

### Classes, clustering and sampled groups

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

### Density and probability measures

- **KL divergence now supports `method="sne"` and `method="tsne"`.**
  Both fit the input perplexity and share probabilities at the same target.
  The t-SNE option `scale="optimal"` searches over positive scales and both
  limits. The default density score keeps `sigma=0.1` and uses stable
  evaluation near zero. Supplying invalid or conflicting caches raises an error.
- **Distance-to-Measure now offers `method="chazal"` with explicit `mass`.**
  Inspect the pointwise distances and their normalized values in
  `last_run_info`. NumPy shares sorted rows across masses. The default
  `method="topoae"` keeps `sigma=0.1` and handles extreme coordinate scales.

### Distances and regional geometry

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
- **Gap Index uses the paper denominator by default.** Set
  `denominator_floor=1e-6` to reproduce the 0.5.4 denominator. The weight
  remains the larger area share. Projected rows must be distinct and span
  a plane. Exact geometric predicates retain all vertices and resolve
  empty-circle ties by coordinate order. The scalar key is `gap_index`
  and `compute()` exposes the matched triangles and signed changes.

### Runner reuse and computation

- NumPy runners support deep copying, pickling and transfer to worker processes
  before and after a measurement.
- `runner.spec_list` preserves explicit choices. A new runner recalculates
  automatic defaults such as the SnC neighborhood size and CADI draw count
  for its dataset. Inspect effective settings, resource use and consumer
  indices in `runner.last_run_info`.
- NumPy shares neighbor tables and selected ranks across compatible measures.
  It can count ranks without sorting entire rows, refine close Euclidean
  distances and average T&C penalties over ties at the cutoff. The neighbor
  search can use trees, symmetry or bounded integer dot products.
- Spearman and Non-Metric Stress can share the original distance ordering
  and reordered projected distances. The NumPy runner checks compact sort
  keys against full-precision values. In-memory MLX and PyTorch runs use
  the chosen precision in both spaces.
- NumPy can reuse distance blocks for DTM and density KL across masses and
  bandwidths. Chazal DTM can order a prefix for small masses. SNE and t-SNE
  can reuse distance storage during fitting and evaluate large t-SNE losses
  in blocks.
- NumPy can build pair distances for correlation and Stress using exact
  integer dot products within the existing pair memory budget.
- Label T&C reuses class centroids for binary DSC comparisons. Repeated
  projections can reuse original DSC and CH-A scores when class assignments
  and options match.
- Gap Index batches Delaunay edge checks and resolves uncertain cases with
  exact integer tests. It reuses orientation determinants as projected areas.
  Euclidean and cityblock calculations can batch exact area calculations
  for both integer and floating-point coordinates within safe bounds.

### Documentation and verification

- The measure guide lets readers filter by question, label requirements
  and pointwise support. A Swiss roll example compares PCA with Isomap.
  New guides cover migration from 0.5.4 and reproducible evaluation.
- All 22 measures have formula and source documentation, executable examples
  and numerical checks for both standalone functions and the NumPy runner.
  The comparisons include supported pointwise outputs.
- The verification table distinguishes numerical comparisons from Lean
  proofs of selected properties. Examples include sharp score bounds,
  the effect of ties, and projections with high distance correlations
  in which every nearest neighbor changes.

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
