# ZADU microbenchmarks

These benchmarks isolate metric kernels from dimensionality reduction and from
distance/kNN resource construction. They compare the current exact implementation
with intentionally slow reference formulas used before the 0.5.1 acceleration
work.

Run the default workload from the repository root:

```bash
python benchmarks/benchmark_numpy_kernels.py
```

Choose the workload and optionally save a machine-readable record:

```bash
python benchmarks/benchmark_numpy_kernels.py \
  --samples 2000 --dimension 50 --neighbors 20 --repeat 5 \
  --json benchmarks/result/numpy-kernels.json
```

The report includes input shape, dtype, median reference/current runtime,
speedup, absolute score delta, process peak RSS, Python/NumPy versions, and
platform information. RSS is process-wide and is not an allocation delta.

The PR targets are 10x for T&C and class-aware T&C, 4x for MRRE, 5x for LCMC,
10x for Neighborhood Hit, 50x for Topographic Product, and 1.5x for Procrustes
on a representative large input. These are review targets, not shared-CI timing
gates; noisy pull-request runners only enforce correctness.

## 0.6.0 candidate comparison

The [report](../docs/performance/0.6.0-benchmarks.md) and
[recorded timings](../docs/assets/benchmark-060-m4.csv) compare two Git snapshots on
the same Apple M4. Use a full clone with the release tag and candidate commit.
From the repository root on Apple Silicon, run the following in a fresh
environment with Python 3.12.

```bash
python -m pip install -e ".[dev,mlx]"
work=$(mktemp -d)
mkdir "$work/base" "$work/candidate"
git archive v0.5.4 src/zadu | tar -xf - -C "$work/base"
git archive 12d99b7976baa5aaeb93aeda8ceb9c0bab106090 src/zadu | tar -xf - -C "$work/candidate"
python benchmarks/benchmark_060.py --base "$work/base" --candidate "$work/candidate" --out "$work/results"
```

For a CPU run on macOS or Linux, install `.[dev]` and add `--backend numpy`.
Use `--backend mlx` for the Metal subset. An interrupted run can resume with
`--resume` in the same directory if the sources, script and environment are
unchanged. Each JSON file contains input hashes, specifications, scores,
timings, providers and memory measurements. The combined run writes
`timings-both.csv`. The `base` and `candidate` profiles use version defaults
with fixed seeds. The `earlier` profile switches the candidate to earlier
scoring conventions where possible. Blank speed ratios indicate the baseline,
a changed convention, an unmatched comparison, or an MLX request that ran
entirely on the CPU. To regenerate the chart
from the committed CSV, run `python benchmarks/plot_060.py`.

## Release-history comparison

Compare the current source against the stable 2023 tag and the release
immediately before the 0.5.1 acceleration work under one interpreter/dependency
environment:

```bash
python -m pip install -e ".[dev]" -r benchmarks/requirements-history.txt
export NUMBA_ENABLE_CUDASIM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

git worktree add --detach /tmp/zadu-v0.1.1 v0.1.1
git worktree add --detach /tmp/zadu-v0.5.0 v0.5.0

python benchmarks/benchmark_release_history.py \
  --source 2023-v0.1.1=/tmp/zadu-v0.1.1 \
  --source pre-acceleration-v0.5.0=/tmp/zadu-v0.5.0 \
  --source current=. \
  --samples 500 1000 2000 --dimension 20 --k 20 --repeat 5 \
  --json benchmarks/results/0.5.1/history-default.json
```

The worker runs every source in an isolated process and reports constructor,
first-evaluation, warm median, process peak RSS, score deltas, revisions, and
environment metadata. Use `--suite` to select a common workload or
`--embeddings 8` for repeated evaluation. To compare one current explicit
backend with historical defaults, add for example:

```bash
--accelerated-label current --backend mlx --device gpu --dtype float32
```

This is a same-machine source comparison, not a reconstruction of 2023 hardware
or dependencies. Metric fixes can also invalidate equal-work claims; inspect the
reported score delta and the full
[0.5.1 report](../docs/performance/0.5.1-acceleration-report.md).

## Pair-resource planner

Compare the legacy two-dense-matrix path with the fused exact pair-resource
planner in isolated child processes:

```bash
python benchmarks/benchmark_pair_resources.py \
  --samples 2000 --dimension 20 --repeat 5
```

Use `--memory-budget 16MiB` with the example workload to exercise block
streaming. The JSON report includes cold resource construction, warm repeated-
embedding time, isolated process peak RSS, planned cache/peak bytes, selected
strategy, speedup, and maximum score delta. Peak RSS remains process-wide rather
than an allocation delta.

## Ordered-pair planner

Compare the legacy dense Spearman/Non-Metric Stress path with the shared exact
condensed/order resources:

```bash
python benchmarks/benchmark_ordered_pair_resources.py \
  --samples 2000 --dimension 20 --repeat 5 \
  --memory-budget 64MiB --temporary-budget 512MiB
```

The three isolated modes are the legacy dense reference, the default in-memory
condensed order, and exact external ordering. The JSON report separates cold
construction from a warm repeated embedding, process peak RSS, planned RAM and
temporary bytes, observed temporary peak, slowdown from disk I/O, and maximum
score delta. The external mode deliberately recomputes and cleans its pair
workspace for each embedding instead of retaining unbounded order files.
The maintained Apple M4 `n=2,000` record is stored in
[external-pair-ordering-m4.json](results/post-0.5.1/external-pair-ordering-m4.json).

## Density resources

Compare dense Gaussian-density construction with the exact two-pass blockwise
multi-sigma resource:

```bash
python benchmarks/benchmark_density_resources.py \
  --samples 5000 --dimension 20 --sigmas 0.1 0.3 \
  --memory-budget 16MiB --repeat 3
```

The isolated workers report elapsed time, process peak RSS, retained density
bytes, planned working bytes, block shape, and maximum density delta. The Apple
M4 record is stored in
[blockwise-density-m4.json](results/post-0.5.1/blockwise-density-m4.json).

## Mixed pair and neighbor resources

Compare the former exact dense-matrix mixed path with independent condensed
pair reductions and memory-bounded stable float64 kNN:

```bash
python benchmarks/benchmark_mixed_resources.py \
  --samples 2000 --dimension 20 --neighbors 20 \
  --memory-budget 48MiB --repeat 3
```

The isolated workers evaluate LCMC, Stress, and Pearson, separating cold and
warm time, process peak RSS, retained package resources, planned peak bytes,
providers, and maximum score delta. The Apple M4 record is stored in
[mixed-resources-m4.json](results/post-0.5.1/mixed-resources-m4.json).

## Gap Index triangle kernels

Compare scalar arbitrary-precision integer arithmetic with the current
blocked Euclidean area calculation. Both use the same integer square root
and normalize before converting to float.

```bash
python benchmarks/benchmark_gap_index.py \
  --samples 50000 --dimension 20 --repeat 3
```

The two isolated workers use the same deterministic SciPy Delaunay triangles.
They report median area time for both spaces, process peak RSS, original block
shape, retained area bytes, score and score delta. The benchmark checks the
digest of the triangle IDs and both normalized area arrays. It excludes
mesh construction and certification. For end-to-end GI timings, use
`benchmark_060.py`. The historical Apple M4 record from the earlier
floating-point benchmark is stored in
[gap-index-vectorized-m4.json](results/post-0.5.1/gap-index-vectorized-m4.json).

## Topographic Product resources

Compare the legacy dense distance/neighbor cache with exact blockwise stable-kNN
and selected-distance execution:

```bash
python benchmarks/benchmark_topographic_resources.py \
  --samples 3000 --dimension 20 --neighbors 20 --repeat 5
```

The report separates cold and repeated-embedding timing, isolated process peak
RSS, persistent cache and bounded-work estimates, and score delta.

## Compact and fused CPU resources

Compare the pre-fusion exact scheduler with compact indices, shared densities,
gathered-rank fusion, and blockwise neighbor statistics:

```bash
python benchmarks/benchmark_compact_fused_resources.py \
  --samples 2000 --dimension 20 --neighbors 20 --repeat 5
```

The report covers eight representative density, rank, and neighbor metrics. It
includes cold and repeated-embedding time, isolated peak RSS, persistent cache
and planned peak bytes, selected fusion strategies, and maximum score delta.

## Steadiness & Cohesiveness CPU execution

Compare the pre-PR dense SNN and scalar cluster-pair path with the exact sparse,
batched single-worker and deterministic multi-worker paths:

```bash
python benchmarks/benchmark_snc_cpu.py \
  --samples 2000 --neighbors 20 --iterations 50 --workers 4 --repeat 3
```

The three modes run in isolated processes and report execution time, peak RSS,
cache/planned-peak bytes, effective workers, and score deltas. Parallel timing
is reported separately because the single-worker path can be faster when native
library calls are short relative to thread scheduling overhead.

## Repeated embeddings

Compare rebuilding a runner for every embedding with manual runner reuse and the
ordered `measure_many()` API:

```bash
python benchmarks/benchmark_measure_many.py \
  --samples 2000 --dimension 20 --embeddings 8 --workers 2 --repeat 3
```

The four modes run in isolated processes: independent runners, a manual reused
runner, sequential `measure_many()`, and bounded parallel `measure_many()`.
Construction is included so the
report separates the benefit of sharing original-space pair orders, rankings,
and maximum-`k` neighbor resources from the small API overhead relative to an
already-correct manual `measure()` loop. It also reports exact score deltas,
process peak RSS, planned collection peak bytes, effective workers, and
reuse-event counts.

For long or generated collections, compare the materialized API with sequential
and bounded-parallel iterator execution in isolated processes:

```bash
python benchmarks/benchmark_stream_measure_many.py \
  --samples 2000 --dimension 20 --embeddings 32 --workers 2 --repeat 3
```

The report includes elapsed time, process peak RSS, the planned and observed
in-flight width, whether run diagnostics were retained, and an exact score
checksum delta. Peak RSS is process-wide; use enough generated embeddings for
their retained input/result footprint to rise above interpreter noise.

## Exact selected-rank design gate

Compare the 0.5.1 full inverse-ranking representation with the production NumPy
blockwise selected-rank resource:

```bash
python benchmarks/benchmark_selected_ranks.py \
  --samples 2000 --dimension 20 --neighbors 20 \
  --memory-budget 16777216 --repeat 3
```

The two implementations run in isolated processes. The full-ranking side is an
independent compatibility oracle; the selected side calls the installed NumPy
provider. The report includes exact array digests, metric-score delta, median
construction time, process peak RSS, retained-array bytes, and the selected
path's planned working bytes and block shape. The design thresholds are
documented in the
[post-0.5.1 exact scaling plan](../docs/development/post-0.5.1-exact-scaling-plan.md),
with the initial [Apple M4 result](results/post-0.5.1/selected-ranks-m4-16mib.json)
and the [production resource plus end-to-end comparison](results/post-0.5.1/selected-ranks-production-m4.json)
kept as machine-readable evidence.

To compare the production NumPy path with one native optional provider through
T&C and MRRE, run each framework in a separate process:

```bash
python benchmarks/benchmark_selected_rank_backends.py \
  --backend mlx --device gpu --dtype float32 \
  --samples 2000 --dimension 20 --k 20 --repeat 15

python benchmarks/benchmark_selected_rank_backends.py \
  --backend torch --device cpu --dtype float64 \
  --samples 2000 --dimension 20 --k 20 --repeat 15
```

The report separates construction/first execution, warm total time, selected-
rank resource time, score delta, transfer time, block shape, and fixed provider
workspace, and emits every warm timing sample so device variance stays visible.
For GPU and MPS, repeat with the budgets expected in production; transfer and
scheduling overhead can reverse the result when a tight budget creates many row
blocks.
The maintained Apple M4 measurements are stored in
[native-selected-ranks-m4.json](results/post-0.5.1/native-selected-ranks-m4.json).

## Optional MLX pairwise provider

Install `zadu[mlx]` on Apple Silicon, then compare cold and warm distance
resource construction against the NumPy/SciPy baseline:

```bash
python benchmarks/benchmark_mlx_pairwise.py \
  --samples 2000 --dimension 20 --kind distance-matrix \
  --device gpu --dtype float32 --repeat 3
```

The report separates input/output transfer, first compile plus execution, and
warm execution time. It also records the memory-bounded block plan and maximum
absolute distance delta. On an Apple M4 with MLX 0.32.1, `n=2,000` and 20 input
dimensions, the warm distance-matrix path measured 3.35x faster than SciPy
(`4.77 ms` versus `15.95 ms`). Condensed pairs measured 1.81x faster (`4.01 ms`
versus `7.27 ms`). Both paths had a maximum absolute float32 delta of `1.70e-6`.
Cold MLX times were about 31 ms, so cold and warm results must not be conflated.

## Optional PyTorch pairwise provider

Install `zadu[torch]`, then compare the exact PyTorch `cdist` resource with the
NumPy/SciPy baseline. Apple Silicon uses `--device mps --dtype float32`; CUDA
and CPU use the same benchmark but must be measured on their target hardware.

```bash
python benchmarks/benchmark_torch_pairwise.py \
  --samples 2000 --dimension 20 --kind distance-matrix \
  --device mps --dtype float32 --repeat 3
```

The JSON separates cold and warm end-to-end construction, provider-reported
input/output transfer and execution time, block bounds, and maximum absolute
distance delta. Results are hardware-specific; support in common code is not a
substitute for a benchmark on a real CUDA machine.

Benchmark stable full/inverse ranking or an exact stable neighbor prefix with:

```bash
python benchmarks/benchmark_torch_neighbors.py \
  --samples 2000 --dimension 20 --k 20 --kind ranking \
  --device mps --dtype float32 --repeat 3
```

The report includes index mismatches against the float64 NumPy baseline;
float32 can reorder nearly equal non-tied distances. PyTorch uses stable full
sorting because `torch.topk` does not promise
stable indices for ties; this preserves ZADU's duplicate-distance contract at
the cost of `O(n log n)` work even for a small neighbor prefix.

Compare sequential and provider-native repeated-embedding execution with:

```bash
python benchmarks/benchmark_torch_measure_many.py \
  --samples 2000 --dimension 20 --embeddings 8 --batch-size 4 --k 20 \
  --device mps --dtype float32 --repeat 3
```

The benchmark reports cold and warm collection timings, score deltas, the
effective native width, and the conservative planned peak. Run CPU, MPS, and
CUDA separately: batching can amortize accelerator overhead while providing no
benefit on a CPU workload.

## Optional MLX neighbor resources

Benchmark the stable full/inverse ranking, ordinary exact kNN, or stable-kNN
resource independently:

```bash
python benchmarks/benchmark_mlx_neighbors.py \
  --samples 2000 --dimension 20 --k 20 --kind ranking \
  --device gpu --dtype float32 --repeat 3
```

Then exercise the resource planner and five downstream metrics together:

```bash
python benchmarks/benchmark_mlx_neighbor_metrics.py \
  --samples 2000 --dimension 20 --k 20 \
  --device gpu --dtype float32 --repeat 3
```

Both reports separate construction/compile and warm execution. The resource
report also records exact index mismatches against the float64 NumPy baseline,
block bounds, distance-source reuse, and zero-copy boundaries. The metric report
compares Trustworthiness & Continuity, LCMC, Neighborhood Hit, Procrustes, and
Topographic Product scores and includes the complete MLX run diagnostics.

On an Apple M4 with MLX 0.32.1, `n=2,000`, 20 input dimensions, and `k=20`,
warm full ranking measured 23.75x faster than NumPy (`10.56 ms` versus
`250.88 ms`) and stable-kNN measured 20.30x faster (`7.11 ms` versus
`144.28 ms`). The five-metric warm suite measured 11.38x faster (`33.64 ms`
versus `382.84 ms`) with a maximum absolute score delta of `1.40e-6`.

Standalone ordinary kNN measured `7.64 ms` in MLX versus `4.27 ms` in FAISS, so
FAISS was the faster historical standalone path. The current default instead
uses memory-bounded NumPy/SciPy float64 kNN because FAISS required an implicit
float32 conversion that could reverse nearly equal neighbors. MLX uses a stable
full-order prefix because an `argpartition` boundary does not define
duplicate-distance tie order; exact tie repair was slower than MLX's stable sort
in the same benchmark. Score and index deltas are reported rather than hidden.

## 0.6.1 differentiable training baseline (O1)

The CPU target is a **30×** speedup over the pre-optimization source
`e4957d31ab9d2bf9e399471c0a6e9df7fc5e71e5`. Use four CPU threads and
float64 for both runs. The GPU target is **10×** over the optimized
four-thread CPU at matching precision, on the same host. Also report
one-thread CPU results and per-metric ratios. Do not mix CUDA and MPS
or substitute CPU float64 as the denominator for MPS float32.

Use the same frozen inputs, benchmark files, software environment and
hardware for both revisions. Only change the installed ZADU source.
These targets apply to the geometric mean of the 200 matched ratios
across ten real datasets and 20 primary objectives. Report regressions
even if the aggregate clears its target. Extra variants and synthetic
sizes are separate diagnostics.

Install the checkout with `python -m pip install -e ".[torch]" psutil pillow`.
The commands below write to the ignored `benchmarks/result/` directory.
Download the external datasets once, then keep the frozen files for all
subsequent runs.

```bash
root=benchmarks/result/o1
python benchmarks/benchmark_training.py freeze "$root/raw" "$root/inputs" --download
for profile in cpu4-f64 cpu1-f64 cpu4-f32 cpu1-f32 mps-f32
do
  python benchmarks/benchmark_training.py run "$root/inputs" "$root/before" --profile "$profile"
done
```

Run only the profiles supported by the host. On a CUDA host, include
`cuda-f32` and `cuda-f64` with matched CPU runs. MPS uses float32.
The selected device is the embedding's device. In this baseline some
losses explicitly transfer data to CPU, including the rank objectives,
Label T&C, Topographic Product and Gap Index. Include transfers and
synchronization in timings. A device run does not imply native execution
of every operation. Use fresh output directories for different code or
protocols. Successful cells resume on matching metadata. Errors remain
in JSON and cause a nonzero exit.

### Workloads

| Input | Rows | Features | Source and preparation |
| --- | ---: | ---: | --- |
| Iris | 149 | 4 | scikit-learn, first unique rows |
| Wine | 178 | 13 | scikit-learn, standardized |
| Seeds | 210 | 7 | [UCI Seeds](https://archive.ics.uci.edu/dataset/236/seeds), standardized |
| Ionosphere | 350 | 34 | [UCI Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere), standardized, first unique rows |
| Breast Cancer Wisconsin | 569 | 30 | scikit-learn, standardized |
| Digits | 1,797 | 64 | scikit-learn |
| MNIST | 2,000 | 784 | proportional test sample |
| Fashion-MNIST | 2,000 | 784 | proportional test sample |
| USPS | 2,000 | 256 | proportional LIBSVM test sample |
| COIL-20 | 1,000 | 16,384 | 50 views per object |

The sampled datasets use seed 42. Fit full-SVD PCA before removing any
duplicate rows. Save X, labels, source row IDs and 2D coordinates with
a SHA-256 digest covering shapes, types and bytes. For GI on MNIST,
Fashion-MNIST and COIL-20, use the exact byte units from the GI benchmark,
after checking the conversion round trip. Other inputs retain the supplied
units. The precision profile controls Y. The original arrays and some
internal CPU computations retain their own precision.

The primary cases are in `PRIMARY` in [benchmark_training.py](benchmark_training.py).
Use k = 10 where applicable, the mean for directional losses, t-SNE KL
with fixed scale and perplexity 30, TopoAE DTM, undirected ND, fixed-label
Silhouette, Label T&C with DSC, sampled CADI with seed 42 and fixed-face
GI. SnC and external validation are evaluation-only. For the eight extra
variants and independent scaling study, run

```bash
python benchmarks/benchmark_training.py run "$root/inputs" "$root/before" \
  --profile cpu4-f64 --cases kl_div.sne kl_div.density dtm.chazal ivm.ch ivm.db nd.directed l_tnc.ch_a gi.soft

python benchmarks/benchmark_training.py freeze "$root/raw" "$root/inputs" --datasets synthetic-500 synthetic-1000 synthetic-2000 synthetic-5000 synthetic-10000
python benchmarks/benchmark_training.py run "$root/inputs" "$root/before" \
  --profile cpu4-f64 --datasets synthetic-500 synthetic-1000 synthetic-2000 synthetic-5000 --repeats 3 --steps 1
python benchmarks/benchmark_training.py run "$root/inputs" "$root/before" \
  --profile cpu4-f64 --datasets synthetic-10000 --repeats 3 --steps 1 \
  --cases tnc ca_tnc mrre lcmc nh dsc cadi l_tnc gi proc topo
```

Synthetic samples are nested prefixes of a 32-dimensional Gaussian mixture
with ten equally represented classes and seed 42. Fit PCA per size. The
10,000-row command above starts with 11 cases. One dense float64 array at
that size takes 800 MB and some objectives keep several arrays live. To
complete the other nine cases when memory allows, isolate each in its own
process. On the baseline M4, some of these processes exceeded 6 GiB RSS.

```bash
for case_id in srho nm_stress dtm ivm stress sn_stress pr kl_div nd
do
  python benchmarks/benchmark_training.py run "$root/inputs" "$root/before" \
    --profile cpu4-f64 --datasets synthetic-10000 --repeats 3 --steps 1 --cases "$case_id"
done
```

### Reading a comparison

```bash
python benchmarks/compare_training.py "$root/before/cpu4-f64" "$root/after/cpu4-f64" "$root/cpu.csv" --goal cpu
python benchmarks/compare_training.py "$root/after/cpu4-f32" "$root/after/mps-f32" "$root/mps.csv" --goal gpu
```

With `--goal`, use clean library sources. The comparison exits with a nonzero
status when the speed target is missed or a cell fails validation. Omit
the flag for exploratory comparisons.

Each JSON includes construction, first loss plus backward, five warmed
forward/backward samples on identical coordinates and the wall time of
three Adam updates. The optimizer uses the public `loss()` with a learning
rate of 0.03 times the initial coordinate standard deviation. This measures
a user training loop. The convenience `optimize()` uses CPU float64 and
can reuse additional state or select another checkpoint. Construction
excludes the input file, PCA and initial device copy. The first call can
include compilation. BLAS is limited to one thread. Use the median of
the paired forward and backward times because some kernels compute the
gradient in forward. Synchronize at timing boundaries. Host RSS and live
MPS allocations are sampled every 5 ms during construction and the first
pass. CUDA reports the allocator high-water mark over this interval.
Samples can miss short peaks. RSS includes process state, allocator reuse
and imports. For isolated memory comparisons use one case and dataset
per fresh process.

The comparison uses initial loss and full gradient L2 error with
`error <= atol + rtol * reference_norm`. Defaults are (1e-11, 1e-8) for
float64 and (1e-6, 1e-3) for float32. These are screening thresholds.
Inspect small gradients, ties and change in the final embedding separately.
Missing cells, failed runs or drift suppress the validated aggregate.
The CSV retains the observed ratios, maximum gradient error and RMS
coordinate differences after training. The matching test suite remains
necessary even when the performance comparison passes.

## End-to-end training validation

Use the frozen inputs above to check the public CPU optimizer and the
scores of its returned layouts. The default run covers the 20 primary
cases and eight extra configurations, with 200 Adam updates at a fixed
learning rate of 0.1. Use a separate output directory for each setting.

```bash
python benchmarks/validate_training.py "$root/inputs" "$root/validation"
python benchmarks/validate_training.py "$root/inputs" "$root/label-lr-001" \
  --cases l_tnc l_tnc.ch_a --lr 0.01
python -m pytest -q verification/test_training_integration.py
```

Each JSON contains the full training history, starting and returned
losses, the selected step and both `measure()` results from a fresh
evaluator. Each NPZ contains the initial gradient and returned
coordinates. Failed cases retain an error record and cause a nonzero
exit. Running the same command again checks the completed records and
retries failures.

Check the returned step when interpreting the results. GI returns the
earliest minimum exact gap score, which can occur before the last step.
For Topographic Product compare absolute scores. For directional cases
inspect each direction as well as their mean. CADI reports the training
sample (seed 42) and a second estimate using 25,600 triples
(seed 314159) with matched draws at the two endpoints.

The checks compare recorded losses, scores and coordinate selection.
A lower soft objective can coexist with a worse evaluation score.
The small offline tests separately replay all configurations using
`loss()` with PyTorch Adam and compare the entire loss sequence and
returned coordinates.
