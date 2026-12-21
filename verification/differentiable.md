# Differentiable ZADU development log

## 0.6.1 scope

The experimental `loss()` and `optimize()` interfaces cover 20 of the 22
registered metrics. Steadiness and Cohesiveness (`snc`) and Clustering
and External Validation (`c_evm`) remain available for evaluation through
`measure()`. The sections below describe the supported training options for
each metric.

## 2026-12-21 · Repeated CPU losses and planar fits

[Label partitions](../src/zadu/_training_labels.py) for DSC, Label T&C,
IVM, CA-T&C and NH are keyed by dtype, a snapshot of label values and
the required minimum class count. A runner retains at most one partition.
Object labels, wide values and unsupported dtypes go through validation
on each call. The partition is excluded from serialization. No embedding
values, scores or gradients are reused between training steps.

For ordinary 2D CPU coordinates, one scan computes the largest magnitude
among varying columns. Power-of-two scaling and the collapsed-input
rules are unchanged. The two fast fits below require float64 and at
least 128 observations.

- [Procrustes](../src/zadu/_proc_loss.py) orthogonalizes the two columns
  of each patch cross-product with a Jacobi rotation. Their lengths give
  the singular values. Normalizing the columns and undoing the rotation
  yields the polar factor used by the first derivative. The SVD path
  handles ill-conditioned patches, nearly exact fits and extreme scales.
- [Label T&C](../src/zadu/_label_cpu.py) differentiates each soft DSC
  margin, its two moving centers and the pair scatter. Pairs with an
  uncertain penalty sign fall back to the PyTorch graph. Higher
  derivatives also rebuild that graph. CH-A keeps its existing formula.

[Regression tests](test_training_o11.py) compare the two paths, including
higher derivatives for Label T&C, rank-deficient Procrustes patches,
changed labels, inference mode, serialization and non-contiguous inputs.

## 2026-12-21 · CPU ordering, projection and neighborhood losses

For large inputs, Spearman uses a coarse histogram per worker and fills
each bucket in source order. The second pass sorts the original distances
inside those buckets. The combined order is checked before use. A failed
distribution or order check returns to the existing sorting path.
The extra temporary storage is one distance and one 32-bit index per
pair during partitioning. The window comparisons still use float64.

Non-metric stress splits the original pair order only between distinct
keys. Workers apply the existing pool-adjacent-violators algorithm to
whole tie groups. Their fitted blocks can be merged in order because
extending an interval can pool adjacent blocks without splitting a
local block. The merge retains weights and compensated sums. A feasible
local interval has no stack, so in that case we repeat the global fit
and preserve the exact zero-residual shortcut.

MRRE estimates each starting cutoff from the larger odds and five
moments of the smaller ones. Only the starting guess uses a series
expansion. The final membership mass, slope, cost and derivative use
all candidates. When the mass or slope check fails, the worker discards
the slot statistics and calls the existing solver before updating the
gradient.

ND combines the residual subtraction and sign reductions. If rounding
could change the winning sign, the serial reduction resolves the choice,
including the averaged subgradient at equal energies. A small transpose
buffer improves locality in the undirected derivative. Both dense
matrix products remain in the objective.

```bash
python -m pytest -q verification/test_training_o10.py verification/test_rank_streaming.py
```

## 2026-12-21 · CPU workers, class derivatives and adaptive rank kernels

Repeated CPU losses can reuse up to three helper threads per process.
The calling thread takes the last block and partial gradients are combined
in block order. Each call retains its own scratch arrays. The one-thread
path stays serial. See [CPU reductions](../src/zadu/_pair_cpu.py).

[Fixed-label CPU kernels](../src/zadu/_class_cpu.py) support ordinary 2D
float64 embeddings with at least 128 observations. Silhouette uses one row
of distances per worker. Only members of the own and nearest rival classes
contribute to the row derivative. For within-class mean distance a and
rival mean b, the partial derivatives of the row loss are b / max(a,b)² and
−a / max(a,b)². Singleton rows have constant loss but still contribute to
distances in other rows. DSC differentiates the two moving centers and the
total scatter. Both kernels retain the PyTorch graph path for uncertain
rival ordering, unsafe scales and higher derivatives.
[Tests](test_cpu_training_reuse.py) compare gradients and Hessian-vector
products after label replacement and exercise simultaneous callers.

The rank solvers below now use a safeguarded Halley update. On Metal each
thread handles up to eight observations. The launch width is rounded up
to a whole number of 32-lane SIMD groups. A single SIMD group can reduce
without shared memory. The final accepted mass calculation supplies the
weighted derivative sum. The cutoff tolerance and reference paths remain
in force.

## 2026-12-21 · Single-call MPS reductions

For the supported pair, neighborhood and profile kernels,
[the final reduction](../src/zadu/_training_mps.py) combines the coordinate
range and finiteness check with the loss sum. The host reads two floats
together. The scalar returned to autograd stays on MPS. Scale-normalized
Stress and Pearson still compute a power-of-two scale before the pair
kernels, which read it directly from device memory. For ND, the final
reduction also adds the selected score to the numerical guard.

Checks are local to one call. Constant objectives, unsupported configurations
and CADI draws with mutable generators retain early validation. A nonfinite
projection must never advance a random draw. A numerical guard can trigger
additional work on the reference path. These changes apply to individual
calls. The optimizer still checks speculative updates in groups.

DSC calculates total scatter in an extra SIMD group of the class-center
kernel. DSC, Silhouette, CA-T&C and NH enqueue private snapshots of their
integer label indices without waiting for each copy. They rebuild those
indices for each new label argument.

## 2026-12-21 · Adam on Apple GPUs

Use `device="mps"` to opt into float32 optimization on an MPS-enabled Mac.
The default `device="cpu"` keeps the original float64 behavior.

```python
import numpy as np
from zadu import ZADU, make_spec

x = np.random.default_rng(42).normal(size=(512, 16))
runner = ZADU([make_spec("tnc", k=10)], x)
embedding, history = runner.optimize(
    init="pca", device="mps", steps=200, lr=0.03, return_history=True
)
```

The MPS option supports 2D embeddings with `stress`, `sn_stress`, `pr`,
`kl_div` (t-SNE with `scale="none"`), `tnc`, `ca_tnc`, `mrre`, `lcmc`,
`nh` and `nd`, along with the ten cases below. An unavailable
MPS device raises an error. Initial coordinates are copied and checked
again after conversion to float32. The result is a NumPy float32 array.
Each requested history includes the initial evaluation and the evaluation
after every update. CPU and MPS trajectories can differ in finite precision.

| Metric | Work performed on MPS | CPU work and limits |
| --- | --- | --- |
| `dtm` (TopoAE) | Density, diameter and their derivatives | Ambiguous diameters or near-equal densities use the checked graph. |
| `ivm` (Silhouette) and `dsc` | Class reductions and gradients, including moving DSC centroids | Labels are grouped on CPU. Ambiguous rivals and more than 128 groups use CPU class sums to keep the order reproducible. |
| `cadi` | Sampled angles and a deterministic sum per point | Sample once per optimization. Exact sampling and draws above two million triplets use the checked graph. |
| `proc` | Local 2D fit and gradient for 3 ≤ k ≤ 32 | Cache compressed input patches. Ill-conditioned fits use the SVD path. |
| `nm_stress` | Pair lengths, residual and gradient | Fit the monotone sequence on CPU. Primary ties use the checked graph. |
| `srho`, `topo`, `l_tnc`, `gi` | Adam and its moments | CPU computes the objective and gradient on each step. GI returns the best observed coordinates. |

The [profile kernels](../src/zadu/_profile_mps.py) and
[fit kernels](../src/zadu/_fit_mps.py) target 128 to 32,768 observations.
The checked paths also handle smaller inputs and missing compilers.
For Chazal DTM, other IVM measures and non-t-SNE KL, use CPU optimization.
The [device tests](test_profiles_mps.py) cover first derivatives, fallback
paths, fixed CADI draws and comparisons with explicit Adam steps.

[The optimizer](../src/zadu/_optimization_mps.py) enqueues up to 16
evaluations before reading loss and validation data on the host. Objectives
that use original neighbors for T&C, class-aware T&C or MRRE use up to
four because a single ambiguous derivative can invalidate a suffix.
Every pending step retains its own coordinates and both Adam moments.
An unsafe step is recomputed from its saved state using the checked loss
path. Subsequent states are discarded and the step counter resumes at the
correct bias correction. The next group starts at one evaluation and
grows after successful checks. Unsupported kernel sizes and temperatures
use checked steps throughout. These can require CPU work.

The [optimizer tests](test_optimization_mps.py) compare against explicit
PyTorch Adam updates and inject a bad gradient midway through a group
to check recovery. Benchmark complete loops separately from single
`loss()` calls because the synchronization patterns differ.

## 2026-12-21 · Apple GPU training

Pass a contiguous, zero-offset two-dimensional float32 embedding with
`device="mps"` to `loss()` on a build exposing `torch.mps.compile_shader`.
Original-space targets are still prepared on the host. The projection,
loss reduction and first derivative can run on Metal. Validation reads
scalar results back on the host. CPU and CUDA `loss()` calls use their existing paths.

- [Pair kernels](../src/zadu/_training_mps.py) support 128 to 32,768
  rows, subject to available memory. They read condensed targets and
  reduce moments over unordered pairs. Each endpoint computes its own
  derivative to avoid scatter atomics. The projected distances and
  triangular index arrays are never materialized by these kernels.
  Stress, scale-normalized Stress, Pearson and t-SNE KL rebuild their
  PyTorch graphs for higher derivatives and near-perfect fits.
- [Neighborhood kernels](../src/zadu/_rank_mps.py) support 128 to 2,048
  rows, k up to 32 and temperatures from 0.02 to 1. One group of 32 to 256
  threads processes all candidates for an anchor. The host supplies
  original ranks, boundary weights and the selected tie policy. As in
  the CPU path, class masks affect costs while every nonself candidate
  contributes to rank and mass. A dense coefficient matrix stores row
  derivatives until both endpoints can gather them. This costs up to
  16 MiB per float32 matrix. ND additionally forms dense overlap and
  derivative products. The original targets are reusable across steps.
- The previous calculation handles unresolved cutoffs, ambiguous
  derivative signs, large original tie groups and unsupported inputs.
  No caller-owned label buffer or live gradient graph is cached. The six neighborhood
  losses continue to support first derivatives only.

[Device checks](test_training_mps.py) exercise native dispatch, CPU parity,
changes of direction and labels, second derivatives for pair objectives,
coincident points, invalid inputs and fallback behavior. Benchmark both
devices on the same host and dtype. Include synchronization, transfer
and backward costs. On small inputs launch overhead can dominate.

## 2026-12-21 · CPU training for ND, Spearman, GI and Topographic Product

- ND computes Euclidean lengths in worker-local rows and recomputes them
  during backward. It still forms the dense soft adjacency and computes
  the full neighborhood overlap. The matrix products remain cubic in time
  and storage remains quadratic in the sample count.
- Spearman can reuse the NumPy provider's original pair order. Each worker
  starts its segment of the globally sorted projected distances by finding
  the first active comparison. Backward reuses the strict window boundaries.
  All unordered pairs participate, including tied distances.
- GI retains one mesh and the corresponding input areas for non-callable
  metrics. Reuse requires consistent orientation, the current convex hull
  and legal Delaunay edges under the existing tie rule. If validation fails,
  the mesh is rebuilt. Shared faces can still reuse input areas. Projected
  areas and soft alternatives are evaluated at the current coordinates.
  Repeated calls on one layout can therefore benefit more than Adam updates.
- For small k in 2D, Topographic Product scans points sorted along the
  widest axis. A coordinate lower bound excludes distant candidates.
  Uncertain neighbor orders use the evaluator's tie handling. Unsupported
  shapes, scales and large neighborhoods use the standard neighbor search.

[CPU regression tests](test_training_kernels.py) cover dense references,
thread boundaries, changed triangulations and ambiguous nearest neighbors.

## 2026-12-21 · Soft neighborhood training

[The shared CPU implementation](../src/zadu/_rank_loss.py) handles T&C,
class-aware T&C, MRRE, LCMC and NH. It reuses O(n) scratch per worker.
It includes every nonself candidate in the cutoff and rank calculations.
Class masks apply only to the loss terms. Backward still supports first
derivatives only.

For each row let u_j = exp(−z_j / τ) with zero odds for the anchor.
At a positive factor f, the membership is a_j = f u_j / (1 + f u_j).
Write m = Σ a_j, s = Σ a_j(1 − a_j), h = Σ a_j²(1 − a_j) and e = r − m.
Multiplying f by 1+d changes a_j by d a_j(1 − a_j)/(1+d a_j).
Halley's update gives d = e s / (s² − e h). If the denominator is
nonpositive or the multiplier falls outside [0.1, 10], the log-Newton
step adds log(r / m) m / s to log f. The initial guess is r / Σ u_j.
MRRE uses the accepted moments to predict the next starting point.
The CPU solver still requires mass error at most 2e−14 r. A small slope,
an unsafe range or a failed iteration triggers a bracketed solve centered
on the two boundary distances.

For MRRE, if the original integer rank is q, the difference between
consecutive relative costs is −q / (r(r+1)) for q ≤ r and +q / (r(r+1))
otherwise. The last slot retains its full cost. The value uses successive
memberships and the gradient uses these cost differences.

The fixed MRRE table stores ranks. T&C and CA-T&C store twice the mean
positive excess in each original tie interval. An interval wholly beyond k
starts at a doubled excess of at least two. This leaves code one for the
single interval that can cross k in each row. Its mean is kept separately
in float64. The table uses two bytes per entry through n = 32,768 and four
bytes above that. Index-resolved prefix objectives can reuse NumPy's
existing original neighbors, including LCMC and MRRE missing. NH uses
only labels and the projection.

[Regression checks](test_rank_streaming.py) compare successive cutoffs to
scalar roots, exercise the cold fallback with reused storage, verify the
fractional tie case, and check derivatives using independent dense oracles.

## 2026-12-21 · Streaming CPU training

The [pair reductions](../src/zadu/_pair_cpu.py) and
[profile reductions](../src/zadu/_profile_cpu.py) handle ordinary CPU
embeddings with two columns and at least 128 observations. They process
interleaved rows with up to four workers, bounded by the PyTorch thread
setting. Below 512 rows they use one worker. Each worker uses O(n)
temporary space. Original distances and probabilities can still occupy
O(n²) space. The first call can include Numba compilation and preparation
of the original data. The [training benchmark](../benchmarks/README.md)
records these costs separately from repeated forward and backward calls.

- Stress accumulates residuals and gradients together. Fitted Stress
  and Pearson first reduce the moments needed for their global scales.
  Single-spec NumPy runners reuse compatible original condensed distances.
- For t-SNE, accumulate the attractive and repulsive derivatives separately
  and divide the latter by the joint normalizer once it is known. SNE
  retains its directed per-row normalizer and excludes the self-pair.
- The TopoAE and Chazal reductions recompute coordinate differences during
  backward. They split the derivative over tied diameter pairs. Chazal
  also divides the remaining mass among all neighbors tied at the cutoff.
- The PyTorch graphs handle higher derivatives, exceptional scales, and
  other devices and dimensions. Some near-equality cases also use these
  graphs, which can require quadratic workspace.

[CPU regression checks](test_streaming_loss.py) compare both precisions
against the PyTorch graphs. They also check directional derivatives,
Hessian-vector products, duplicate points, grid ties and target reuse.

## 2026-12-20 · Normalized Stress

The approved objective is squared Normalized Stress (option B). The
experimental `ZADU.loss(y)` accepts one `stress` specification. The 0.6.0
`measure()` score remains unsquared. Starting point is v0.6.0 (f1fce02).

The target stores original distances and their norm. Accelerator targets
also cache unordered pair indices.
Every forward pass builds fresh projected distances. At a coincidence the
pair contributes zero gradient, even if the original pair was separated.
A fully collapsed embedding triggers a warning. A full batch takes O(n²d)
working memory and cannot enforce the evaluation memory budget.

### Reproduce

With the optional PyTorch and development dependencies installed, run

```bash
python -m pytest -q verification/test_stress_loss.py
python benchmarks/benchmark_stress_loss.py
```

Local first-order checks on CPU float64 gave the following maximum absolute
differences. The last row is a separate numerical check of the public
evaluation path using the same array as the gradient test.

| Comparison | Maximum absolute difference |
| --- | ---: |
| Square root of loss vs 19 archived targets | 1.11e-16 |
| Autograd vs the explicit pair sum on 12 coordinates | 2.08e-17 |
| Autograd vs central differences of measure() squared, step 1e-6 | 7.75e-11 |

The loss tests passed 36 cases including CPU and MPS, with one CUDA skip.
The full suite passed 1,434 cases with 38 skips (MLX, legacy SnC, CUDA).
Ruff, Black and strict MkDocs passed. These checks cover selected values
and first derivatives. The existing Lean artifacts concern the original
scores, with no claim of formal verification of autograd.

### Refining a PCA projection

The benchmark uses a 256-point Swiss roll with noise 0.1 and seed 42, PCA
from three dimensions to two, then Adam at learning rate 0.1 for 200 steps.
The uniform scaling comparison is independent of the optimization trajectory.
All reported scores use the evaluation runner with k = 10 for T&C.

| State | Squared loss | Stress | Trustworthiness | Continuity |
| --- | ---: | ---: | ---: | ---: |
| PCA | 0.062628 | 0.250256 | 0.884606 | 0.981885 |
| PCA scaled by 1.128639 | 0.050290 | 0.224255 | 0.884606 | 0.981885 |
| Step 10 | 0.048574 | 0.220396 | 0.887549 | 0.979324 |
| Step 50 | 0.042017 | 0.204982 | 0.918937 | 0.973244 |
| Step 200 | 0.041208 | 0.202999 | 0.937960 | 0.973571 |

RMS displacement was 2.356 coordinate units. Continuity decreased despite
lower Stress. This experiment provides evidence for one initialization
on one synthetic dataset.

On an arm64 Mac with PyTorch 2.14.1, one CPU thread and float64, median
forward and backward times after ten warmup steps were 0.46 and 0.42 ms.
The fixed tensors occupied 783,368 bytes. Peak RSS of the whole benchmark
process, including imported libraries, was 393 MiB.

## 2026-12-20 · Stress coordinate optimizer

The experimental `ZADU.optimize()` supports PCA, seeded Gaussian random starts
and a private copy of supplied coordinates. It performs full-batch Adam
updates in CPU float64 using `loss()`. The optional history reports the
initial state and every updated state. The final state is returned even if
an earlier step achieved a lower loss. A fully collapsed start is rejected.

### Reproduce the five datasets

Install PyTorch and Pillow (included with `.[dev,torch]`). The first run
downloads four image archives or file sets and verifies their SHA-256
digests. The five default datasets use the shared loader in
[`differentiable_data.py`](../benchmarks/differentiable_data.py).
Omit `--download` on subsequent runs with the same output directory.
Use `--datasets coil20` to run only the COIL-20 benchmark.

```bash
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download
```

The test splits of [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist),
[MNIST](https://keras.io/api/datasets/mnist/) and
[USPS](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps)
contributed 2,000 observations each. Sampling used proportional allocation
by class, seed 42 and no replacement. Pixels were mapped to [0, 1].
All 150 [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
rows retained the four input measurements in their original units.

For [COIL-20](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php)
(S. A. Nene, S. K. Nayar and H. Murase, CUCS-005-96, 1996), we used
Columbia's processed grayscale archive. Each object contributes 50 of its
72 views without replacement, using seed 42. Each of the 1,000 observations
retains 128 × 128 pixels flattened in row-major order and divided by 255.
Source row IDs are `72 * (object_id - 1) + view_id`, with objects 1–20 and
views 0–71. The saved row IDs and an offline regression test fix the subset
for future metrics. Labels were excluded from PCA, the optimization
objective and scoring.

Each run started from full-SVD PCA in 2D with 200 Adam steps at learning
rate 0.1. The scale-only baseline multiplies PCA coordinates by
`dot(u, v) / dot(v, v)` for the two condensed distance vectors. Scores
come from `measure()` with k = 10 for T&C. Each Stress score was checked
against the Euclidean norm ratio computed from SciPy pair distances
(absolute tolerance 1e-12).

| Dataset | PCA | Scaled PCA | Final Stress | Trustworthiness before → after | Continuity before → after | Seconds |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Fashion-MNIST | 0.38641 | 0.27105 | 0.24585 | 0.91439 → 0.92436 | 0.96836 → 0.96962 | 8.20 |
| MNIST | 0.63934 | 0.40215 | 0.35746 | 0.74394 → 0.78212 | 0.90889 → 0.91363 | 7.81 |
| USPS | 0.48755 | 0.35516 | 0.29462 | 0.81285 → 0.85953 | 0.94308 → 0.93459 | 7.57 |
| COIL-20 | 0.46433 | 0.34868 | 0.30109 | 0.88794 → 0.90063 | 0.97154 → 0.96253 | 4.80 |
| Iris | 0.04180 | 0.04048 | 0.03272 | 0.98296 → 0.98492 | 0.99082 → 0.99138 | 0.08 |

One CPU run per dataset on an arm64 Mac, PyTorch 2.14.1 with four threads
and single-threaded BLAS. The timings cover the optimizer call including
PCA and target creation. They exclude loading and separate scoring.
The Iris trajectory increased at 41 updates, including the first one.
The last step had the lowest observed loss on all five datasets.
Continuity decreased on USPS and COIL-20. These results concern one sample per dataset.

The initial and final history scores differed from independent evaluation
by at most 5.89e-15. Replaying all five runs from the saved PCA arrays
on the same machine reproduced all 201 loss values and the final coordinates
exactly. Test results after adding the optimizer were 56 passed and one
CUDA skip in the focused module, 1,456 passed and 38 skips in the full
suite. Ruff, Black and strict MkDocs passed.

Stress is ready for review. No other objectives were added.

## 2026-12-20 · Scale-Normalized Stress

The approved approach differentiates the complete fit. At every forward
pass the loss forms a single multiplier `a = dot(u, v) / dot(v, v)` over
all unordered pairs. Both dot products participate in autograd. The sum of
squared residuals divided by the original distance energy is the squared
score. Independent binary units in X and Y keep the internal fit finite
even for opposite extreme scales. These numerical units cancel from the
objective. The optimizer returns the actual final coordinates without
applying the fitted scale. Use `history["scale_normalized_stress"]` for the
square root of each loss.

Coincident pairs use a zero norm gradient. A fully collapsed space raises
an error. No smoothing or extra regularization is applied. A representable
score can still have an unrepresentably small square or an excessively
large derivative near collapse.

### Checks

The 18 archived float64 examples had a maximum score error of 1.11e-16.
On the nine examples with stored Lean results the maximum absolute error
of the squared value was 2.22e-16. These are checks against existing Lean
values. Autograd was tested numerically. On 12 smooth coordinates, the
largest gradient discrepancies were 2.78e-17 against the explicit envelope
derivative and 7.62e-11 against central differences of the squared
`measure()` score with step 1e-6. Both gradcheck and gradgradcheck passed.
The second derivative check matters because freezing a fitted multiplier
can still produce the right first derivative.

The dedicated module had 29 passes and one CUDA skip, including CPU float64
and CPU and MPS float32 checks. The full suite had 1,485 passes and 39
skips (MLX, CUDA and the optional legacy SnC oracle). Ruff, Black and
strict MkDocs passed.

On the same 256-row Swiss roll as above, SN-Stress went from 0.224255 to
0.202954, trustworthiness from 0.884606 to 0.938507 and continuity from
0.981885 to 0.973744. Squared losses at steps 0, 10, 50, 100 and 200 were
0.050290, 0.044495, 0.041355, 0.041203 and 0.041190.

### Five real datasets

Run the previous Stress benchmark first to generate the baseline and its
raw cache. Use a separate output directory for this experiment.

```bash
python -m pytest -q verification/test_sn_stress_loss.py
python benchmarks/benchmark_sn_stress.py --baseline benchmarks/result/stress --output benchmarks/result/sn-stress
```

All three columns below use the original SN-Stress evaluator. Each run
used the same rows and PCA coordinates, CPU float64, 200 Adam updates at
learning rate 0.1 and k = 10 for T&C. The reported gains use the last step.
Every fitted score was checked against a separate SciPy distance calculation
to absolute tolerance 1e-12. Times include target creation for the main
SN-Stress run but exclude PCA and evaluation.

| Dataset | PCA | Stress optimization | SN-Stress optimization | Gain vs PCA | Trustworthiness before → after | Continuity before → after | Seconds |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Fashion-MNIST | 0.271045 | 0.245851 | 0.245833 | 9.3% | 0.91439 → 0.92433 | 0.96836 → 0.96967 | 9.01 |
| MNIST | 0.402147 | 0.357461 | 0.355898 | 11.5% | 0.74394 → 0.80196 | 0.90889 → 0.91652 | 8.56 |
| USPS | 0.355158 | 0.294621 | 0.294588 | 17.1% | 0.81285 → 0.86032 | 0.94308 → 0.93497 | 8.40 |
| COIL-20 | 0.348679 | 0.300702 | 0.290859 | 16.6% | 0.88794 → 0.90845 | 0.97154 → 0.96250 | 3.52 |
| Iris | 0.040482 | 0.032716 | 0.032717 | 19.2% | 0.98296 → 0.98430 | 0.99082 → 0.99132 | 0.09 |

On the 2,000-row inputs warm median CPU times were 14.0–14.4 ms forward
and 27.5–27.7 ms backward across ten timed passes each. Peak process RSS
over the whole benchmark including scoring was about 1.18 GiB. These
single-machine measurements are descriptive.

### Initial coordinate scale

Changing Y to 10Y preserved the initial score within 5.56e-17. On COIL-20
the final score was 0.323375 with learning rate 0.1 and 0.290868 with
learning rate 1.0, versus 0.290859 at the original scale and 0.1.
Changing both scale and learning rate by 10 gave final scores within
1.4e-5 of the original runs across the five datasets. This is an empirical
observation for Adam and these starting points. Training trajectories can
differ even when initial scores agree. No automatic adjustment was added.

### Follow-up for optimize() · automatic learning rate

**Open research item, 2026-12-20.** Evaluate an opt-in automatic learning
rate for scale-invariant objectives. The SN-Stress results below motivate
the experiment. The public default remains a fixed learning rate of 0.1.

| Dataset | PCA, lr 0.1 | 10 × PCA, lr 0.1 | 10 × PCA, lr 1.0 |
| --- | ---: | ---: | ---: |
| Fashion-MNIST | 0.2458327 | 0.2472353 | 0.2458328 |
| MNIST | 0.3558976 | 0.3599562 | 0.3558836 |
| USPS | 0.2945883 | 0.2972284 | 0.2945761 |
| COIL-20 | 0.2908589 | 0.3233749 | 0.2908681 |
| Iris | 0.0327172 | 0.0327148 | 0.0327172 |

The entries are final SN-Stress scores after 200 Adam updates. Scaling
only the coordinates slowed improvement on the four image datasets.
Iris finished slightly lower at the fixed rate. Scaling the learning rate
with the coordinates nearly recovered the original scores across all five.

Candidate experiment: set the initial Adam rate proportional to the RMS
distance of the starting points from their centroid. This length changes
linearly under uniform scaling and is invariant to translation and rotation.
Calibrate the proportionality constant separately. Compare against fixed
rates across seeds, initializations, coordinate scales and objectives.
Record convergence speed, final exact scores, stability near collapse and
the effect on secondary metrics. Keep explicit numeric rates available.
Ordinary Stress depends on scale and needs separate validation.

## 2026-12-20 · Pearson correlation

The approved loss for a single `pr` specification is 1 − r. It is
implemented as half the squared distance between the unit vectors of
centered pair lengths. Signs are preserved. For example, r = −1 has
loss 2 and can be stationary. The history reports `loss` and `pearson_r`
at step 0 through the final update. The three objectives share the
full-batch pair code in `src/zadu/_pair_loss.py`.

### Precision and verification

The training path retains all off-diagonal zero distances and uses a
zero norm gradient at coincidence. A constant distance vector in either
space makes r undefined. Nearly constant Euclidean lengths (spread at
most 0.1% of the maximum) trigger a CPU precision pass. It recovers gaps
relative to the first distance from exact differences of squared lengths.
For projected lengths the normalized gaps are the value at the current
point. The live norm changes relative to this fixed reference retain
the derivatives. Centering cancels the reference length and normalization
cancels the common scale. This correction is rebuilt on every affected
forward pass. The ordinary path stays on the tensor device for Y.

A five-point example with a diagonal perturbation of 2⁻⁵² gave r = −0.25
even when naive pair lengths rounded to a constant. A separate example
with an orthogonal perturbation of 1e-200 also had a finite score, but
a distance derivative exceeded float64 range. Backward raised an explicit
`FloatingPointError` on this example. No epsilon was added.

| Check | Maximum absolute error |
| --- | ---: |
| 1 − loss vs 11 stored scores | 4.44e-16 |
| Loss vs three rational targets from the existing Lean examples | 7.59e-19 |
| Autograd vs the centered distance derivative on 12 coordinates | 1.11e-16 |
| Autograd vs central differences of 1 − measure(), step 1e-6 | 5.90e-11 |
| Score vs independent SciPy distances and NumPy correlation, 30 layouts | 1.47e-14 |
| Initial and final histories vs measure(), 15 optimizations | 7.33e-15 |

First and second derivative checks passed on a smooth input. A separate
first derivative check exercised the precision path. Lean covers the
existing score examples and neighborhood counterexample. Gradients were
checked numerically. The dedicated tests had 24 passes and one CUDA skip.
The full suite had 1,509 passes and 40 skips (MLX, CUDA and legacy SnC).
Ruff, Black and strict MkDocs passed.

### Reproduce

Use the saved Stress raw cache and the SN-Stress outputs generated above.

```bash
python -m pytest -q verification/test_pr_loss.py
python benchmarks/benchmark_pr.py --raw benchmarks/result/stress/raw --baseline benchmarks/result/sn-stress --output benchmarks/result/pr
```

On the 256-point Swiss roll, PCA refinement increased r from 0.858453
to 0.884201. Trustworthiness rose from 0.884606 to 0.938168 and continuity
fell from 0.981885 to 0.974459. At steps 0, 10, 50, 100 and 200 the loss
was 0.141547, 0.125348, 0.116187, 0.115841 and 0.115799.

### Five real datasets

All four layouts were rescored with the same signed Pearson evaluator.
The first three layouts come from the saved runs. We verified source
row IDs and labels before starting the new runs from the same PCA arrays.
The following results use 200 CPU float64 Adam updates at learning rate
0.1. T&C columns compare PCA to Pearson optimization with k = 10.
Timings include target creation and exclude PCA and separate scoring.

| Dataset | PCA r | Stress run r | SN-Stress run r | Pearson run r | Trustworthiness | Continuity | Seconds |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Fashion-MNIST | 0.880225 | 0.918332 | 0.918387 | 0.938265 | 0.91439 → 0.92549 | 0.96836 → 0.96833 | 9.38 |
| MNIST | 0.532426 | 0.657839 | 0.669660 | 0.794342 | 0.74394 → 0.80359 | 0.90889 → 0.90800 | 8.98 |
| USPS | 0.721350 | 0.807280 | 0.807366 | 0.865087 | 0.81285 → 0.86081 | 0.94308 → 0.93330 | 8.90 |
| COIL-20 | 0.785894 | 0.813468 | 0.834871 | 0.873561 | 0.88794 → 0.91195 | 0.97154 → 0.96518 | 3.87 |
| Iris | 0.998384 | 0.998547 | 0.998547 | 0.998855 | 0.98296 → 0.98503 | 0.99082 → 0.99152 | 0.09 |

On MNIST, SN-Stress increased from 0.402147 to 0.437713 despite the
Pearson gain. Continuity decreased on the four image datasets. Changes
on Fashion-MNIST and MNIST were below 0.001. These are single-sample
observations. The last update was reported in every case. The highest
observed r on USPS and Iris occurred at steps 175 and 125 respectively.

For the 2,000-row inputs, median forward and backward times after warmup
were 14.7–14.9 ms and 28.6–28.9 ms respectively. The entire process,
including independent scoring, peaked at about 1.18 GiB RSS.

### Further evidence on automatic learning rates

| Dataset | PCA, lr 0.1 | 10 × PCA, lr 0.1 | 10 × PCA, lr 1.0 |
| --- | ---: | ---: | ---: |
| Fashion-MNIST | 0.938265 | 0.935500 | 0.938265 |
| MNIST | 0.794342 | 0.772743 | 0.794341 |
| USPS | 0.865087 | 0.861228 | 0.865086 |
| COIL-20 | 0.873561 | 0.824120 | 0.873560 |
| Iris | 0.998855 | 0.998855 | 0.998855 |

Initial correlations agreed within 3.45e-15. Multiplying both initial
coordinates and learning rate by 10 reproduced the final correlations
within 1.56e-6. Across all intermediate steps the largest deviation was
1.61e-4. This supports testing an optional scale-aware Adam rate on more
initializations. Automatic adjustment remains an open item.

## 2026-12-20 · Fixed-scale t-SNE KL

`kl_div(method="tsne", scale="none")` uses the full forward KL in nats
as both loss and score. The original conditional probabilities come from
the evaluation plan, including geodesic inputs and limiting bandwidths.
For i < j the cached mass is (p(j|i) + p(i|j)) / n. The projected weight
1 / (1 + ‖yᵢ − yⱼ‖²) is normalized over the same unordered pairs. Pooling
both directions leaves the ratio unchanged. The shared normalizer is
differentiable, including for pairs with zero target mass. All projected
data are recomputed on each call. There is no coordinate scale fit.

The independent test solves for each bandwidth in linear precision using
SciPy softmax and entropy, forms ordered pairs and evaluates
[van der Maaten and Hinton (2008), equations 4 and 5](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf#page=8).
The gradient at i is 4 ∑ⱼ (Pᵢⱼ − Qᵢⱼ)(yᵢ − yⱼ) / (1 + ‖yᵢ − yⱼ‖²).
The check uses eight rows, four original features, two projected
coordinates, seed 42 and perplexity 3.

| Comparison in CPU float64 | Maximum absolute error |
| --- | ---: |
| Three archived fixed-scale examples | 6.66e-16 |
| Loss vs independent ordered pairs | 2.22e-16 |
| Autograd vs the explicit gradient | 1.32e-16 |
| Autograd vs central differences of measure(), step 1e-5 | 1.44e-11 |
| Initial and final histories vs rescoring on five datasets | 2.04e-14 |

First and second derivative checks include a near-perfect fit. For small
losses the implementation sums q − p − p log(q/p) with expm1 near equality.
On CPU float32 with 2,000 points, uniform P and a Gaussian layout scaled
by 0.001, a fused log-softmax gave 1.60e-11 against 7.96e-12 in float64.
Using logsumexp for float32 gave 8.04e-12. Absolute precision is limited
near zero. Tests also cover coincident points, extreme coordinates,
inference-mode caching, geodesic inputs, encoder gradients and unsupported
KL options. A uniform input distribution is valid at perplexity n − 1
even for identical input rows. A collapsed output has zero gradient.

The dedicated tests passed 18 cases including MPS with one CUDA skip.
The full suite passed 1,527 cases with 41 skips (MLX, CUDA and legacy SnC).
Ruff, Black and strict MkDocs passed. These checks are numerical. Existing
Lean results on KL properties do not verify the autograd implementation.

### Reproduce

Use the raw cache and the saved Pearson layouts from the preceding runs.

```bash
python -m pytest -q verification/test_tsne_loss.py
python benchmarks/benchmark_tsne.py --raw benchmarks/result/stress/raw --baseline benchmarks/result/pr --output benchmarks/result/tsne
```

On the 256-point Swiss roll above, KL at steps 0, 10, 50, 100 and 200
was 0.778027, 0.626957, 0.510964, 0.477886 and 0.453745. Trustworthiness
increased from 0.884606 to 0.990003 and continuity decreased from 0.981885
to 0.968188.

### Five real datasets

Both solvers received copies of the same unscaled 2D PCA coordinates
after checking row IDs and labels. Both ran 1,000 updates with perplexity
30. ZADU used PyTorch 2.14.1 CPU float64 Adam at lr 0.1, four threads and
no early exaggeration. Scikit-learn 1.10.0 used exact t-SNE, seed 42,
early exaggeration 12 and automatic learning rate (50 for each run).
The explicit PCA arrays replace scikit-learn's built-in initialization.
All columns use ZADU's evaluation score on the resulting coordinates.
The Stress, SN-Stress and Pearson controls are the earlier 200-step runs.
Only the Adam 200 column is taken directly from the training history.

| Dataset | PCA | Stress | SN-Stress | Pearson | Adam 200 | Adam 1,000 | sklearn 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 2.150134 | 2.011887 | 2.108208 | 2.224995 | 1.206989 | 0.978163 | 0.911643 |
| MNIST | 2.953053 | 2.723595 | 2.775343 | 3.174160 | 1.517435 | 1.189469 | 1.070322 |
| USPS | 2.811246 | 2.579429 | 2.724907 | 2.939669 | 1.318873 | 1.015955 | 0.956323 |
| COIL-20 | 1.271332 | 1.362017 | 1.236979 | 1.488332 | 0.469004 | 0.311706 | 0.251431 |
| Iris | 0.584222 | 0.570112 | 0.558757 | 0.574987 | 0.142897 | 0.127047 | 0.125163 |

T&C at k = 10. Times in seconds cover the input probability fit separately
from ZADU optimization. The scikit-learn column times fit_transform.
All exclude PCA, data loading and independent rescoring.

| Dataset | PCA T / C | Adam T / C | sklearn T / C | Input fit | Adam | sklearn |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Fashion-MNIST | .91439 / .96836 | .98311 / .97745 | .98348 / .97902 | 0.55 | 42.86 | 24.07 |
| MNIST | .74394 / .90889 | .96905 / .94392 | .96870 / .95471 | 0.57 | 43.13 | 24.29 |
| USPS | .81285 / .94308 | .97782 / .96692 | .98044 / .96922 | 0.35 | 43.15 | 24.58 |
| COIL-20 | .88794 / .97154 | .98907 / .98546 | .99432 / .99006 | 1.79 | 10.87 | 6.13 |
| Iris | .98296 / .99082 | .98820 / .98871 | .98966 / .98804 | 0.01 | 0.78 | 0.28 |

Adam attained its lowest observed KL at step 1,000 in all five runs.
Scikit-learn produced a lower final KL in each comparison. The solvers
differ in several settings, so this experiment cannot isolate the cause.
On MNIST, Adam had slightly higher trustworthiness despite higher KL.
Compared with PCA, Adam improved trustworthiness in all five runs and
continuity in the four image datasets. Distance Pearson r fell in every
run. Conversely, maximizing Pearson increased KL on all four image
datasets. Each comparison uses one sample and one starting layout.

On the three 2,000-row inputs, median forward and backward times after
warmup were 15.7–15.8 ms and 26.7–26.9 ms. Peak RSS for the ZADU process
including separate scoring was about 1.30 GiB. Storage for the projected
pair differences scales as O(n²d) for d output coordinates.

## 2026-12-20 · Conditional Gaussian SNE

The experimental `kl_div(method="sne")` objective follows
[Hinton and Roweis (2002), section 2, equations 1–5](https://papers.nips.cc/paper_files/paper/2002/file/6150ccc6069bea6b5716254057a194ef-Paper.pdf#page=2).
For each anchor i, use the fitted input probabilities Pᵢⱼ from the
evaluation plan and normalize exp(−‖yᵢ − yⱼ‖²) over j ≠ i to obtain Qᵢⱼ.
The loss and `kl_divergence` history both report the **sum** of conditional
KL divergences in nats. The coordinate gradient for i is
2 ∑ⱼ (Pᵢⱼ − Qᵢⱼ + Pⱼᵢ − Qⱼᵢ)(yᵢ − yⱼ). Both directions contribute even
though the conditional probabilities can be asymmetric.

SNE and t-SNE reuse the same input fits at a common perplexity. SNE
keeps directed rows and excludes self-pairs before log-softmax. Distant
pairs can have negligible Q and still contribute through their log weights.
A direct rescaling of the entire embedding for extreme inputs erased
short distances with a constant feature of 10³⁰⁰ and caused nonfinite
gradients. The fallback now rescales only rows whose nearest squared
distance overflows and expands the squares around fixed coordinates for
autograd. A required nonfinite log weight raises an error. Tests cover
this case, ties, zero masses, duplicates, constant inputs, numerical
cancellation, caching, encoder gradients, geodesic inputs and history.

### Verification

The independent reference fits the entropy using a scalar root search
over precision, computes a directed Gaussian log-softmax and uses the
explicit gradient above. The small example uses the same eight rows as
the t-SNE check. The real-data check separately fits P from the full
input distances and evaluates all coordinates at PCA and the final
SNE layout, covering 28,600 partial derivatives across ten layouts.

| Comparison in CPU float64 | Maximum absolute error |
| --- | ---: |
| Two archived SNE examples | 2.84e-14 |
| Small example vs independent score | 1.78e-15 |
| Small example vs equation 5 | 2.36e-15 |
| Central differences of measure(), step 1e-5 | 1.03e-10 |
| Five datasets, initial and final loss vs measure() | 2.46e-11 |
| Five datasets, initial and final loss vs independent sums | 2.55e-11 |
| Five datasets, initial and final gradients vs equation 5 | 5.11e-14 |

The largest relative error against independent sums was 4.56e-15.
The dedicated suite passed 12 tests including CPU, MPS and first and
second derivative checks. CUDA was unavailable. The full suite passed
1,538 tests with 42 skips (CUDA, MLX and legacy SnC). Ruff, Black and
strict MkDocs passed. These checks are numerical.

On the same 256-point Swiss roll, loss at steps 0, 10, 50, 100 and 200
was 3941.950517, 2998.139723, 964.205458, 193.243231 and 119.529769.
Trustworthiness went from 0.884606 to 0.939676 and continuity from
0.981885 to 0.986344.

### Reproduce

Use the raw cache and t-SNE benchmark output from the previous section.

```bash
python -m pytest -q verification/test_sne_loss.py
python benchmarks/benchmark_sne.py --raw benchmarks/result/stress/raw --baseline benchmarks/result/tsne --output benchmarks/result/sne
```

### Five real datasets

Both ZADU runs used the saved PCA coordinates, perplexity 30 and 1,000
CPU float64 Adam updates at lr 0.1. This compares the two objectives
under the same optimizer. It omits the original SNE paper's random
jitter. All row IDs and labels matched the previous benchmark. The seven
layouts per dataset were rescored with both KL models, T&C, Pearson,
Stress and SN-Stress. The t-SNE solver outputs were reused from the
previous runs. Scikit-learn provided a t-SNE control only.

The table divides SNE KL by the row count for display. Reduction is
relative to PCA. Time covers ZADU optimization after input fitting and
excludes separate evaluation. The returned layout is always step 1,000.

| Dataset | Rows | PCA | SNE 200 | SNE 1,000 | Reduction | Best step | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 2,000 | 2.694826 | 1.444598 | 1.428608 | 47.0% | 494 | 24.85 |
| MNIST | 2,000 | 3.552651 | 2.348398 | 2.348396 | 33.9% | 328 | 25.10 |
| USPS | 2,000 | 2.490518 | 1.864110 | 1.864113 | 25.2% | 248 | 25.66 |
| COIL-20 | 1,000 | 29.456776 | 2.964283 | 1.088978 | 96.3% | 1,000 | 6.28 |
| Iris | 150 | 0.344149 | 0.127091 | 0.126733 | 63.2% | 994 | 0.62 |

SNE attained the lowest SNE KL among the seven saved layouts on each
dataset. Coordinate scale affects this score. The high initial COIL-20
loss makes its percentage reduction especially sensitive to starting units.
For a common comparison across both probability models, use T&C at k = 10.

| Dataset | PCA T / C | ZADU SNE T / C | ZADU t-SNE T / C | sklearn t-SNE T / C |
| --- | --- | --- | --- | --- |
| Fashion-MNIST | .91439 / .96836 | .95465 / .98643 | .98311 / .97745 | .98348 / .97902 |
| MNIST | .74394 / .90889 | .86447 / .96412 | .96905 / .94392 | .96870 / .95471 |
| USPS | .81285 / .94308 | .89329 / .97595 | .97782 / .96692 | .98044 / .96922 |
| COIL-20 | .88794 / .97154 | .96628 / .99180 | .98907 / .98546 | .99432 / .99006 |
| Iris | .98296 / .99082 | .98593 / .99244 | .98820 / .98871 | .98966 / .98804 |

SNE increased both T and C over PCA on every dataset. Both t-SNE runs
had higher T and lower C than SNE in every comparison. The objectives
differ in kernel, symmetrization and normalization. One initialization
and one sample per dataset cannot isolate these factors. USPS had a
slightly lower loss at step 200 than at 1,000. COIL-20 still improved
substantially after step 200.

On the 2,000-row inputs median warm forward and backward times ranged
from 10.86 to 11.02 ms and from 13.96 to 14.15 ms. The full process
including separate rescoring peaked at about 1.29 GiB RSS.

## 2026-12-20 · Density KL

The default `kl_div` objective follows the density comparison in
[Moor et al. (2020), section 5.1.3](https://proceedings.mlr.press/v119/moor20a/moor20a.pdf#page=6)
and the [authors' evaluation code](https://github.com/BorgwardtLab/topological-autoencoders/blob/db4069a62693320ff22de3373aed8b28543f50a0/src/evaluation/measures_optimized.py#L190-L215).
This experiment optimizes the score directly over 2D coordinates. It does
not train a topological autoencoder.

The input density shares p come from the evaluation plan. Given squared
projected distances S and M = max S, compute Wᵢⱼ = exp(−Sᵢⱼ / M / σ),
rᵢ = ∑ⱼ Wᵢⱼ including the diagonal, and qᵢ = rᵢ / ∑ⱼ rⱼ. Both the loss
and `kl_divergence` report forward KL in nats. Autograd differentiates
the diameter and both reductions. The numerical change of units cancels
in S/M. At tied maxima the derivative of the maximum is shared equally
among attaining entries. This convention handles possible kinks and is
permutation equivariant. Both spaces must have positive diameter.

The independent derivative in `verification/density_reference.py` starts
with Aᵢⱼ = (pᵢ − qᵢ) Wᵢⱼ / (rᵢ M σ). If there are m entries equal to M,
subtract ∑ᵢⱼ Aᵢⱼ Sᵢⱼ / (m M) from each maximal entry of A to obtain B.
Then the gradient at i is 2 ∑ⱼ (Bᵢⱼ + Bⱼᵢ)(yᵢ − yⱼ). This calculation
was derived for the verification suite. It uses SciPy distances and an
independent mass calculation.

### Verification

| Comparison in CPU float64 | Maximum absolute error |
| --- | ---: |
| Eight archived density examples | 1.53e-16 |
| Small example vs independent score, σ = 0.1 | 9.71e-17 |
| Small example vs analytical gradient, σ = 0.1 | 4.16e-17 |
| Central differences of measure(), step 1e-5, σ = 0.1 | 8.84e-12 |
| Five datasets, initial and final loss vs measure() | 2.78e-17 |
| Five datasets, initial and final loss vs independent sums | 4.37e-16 |
| Five datasets, 28,600 partial derivatives vs analytical gradient | 4.44e-17 |

The small example uses the same eight rows as the SNE checks. Tests
include first and second derivatives at σ = 0.01, 0.1 and 1, a separate
tied-diameter check, near-zero KL, duplicates, extreme units, a subnormal
bandwidth, inference-mode caching, geodesic inputs and encoder gradients.
The local series for close masses uses a wider interval in float32.
The dedicated suite passed 23 tests including MPS with one CUDA skip.
The full suite passed 1,560 tests with 43 skips (MLX, CUDA and legacy SnC).
Ruff, Black and strict MkDocs passed. The gradient checks are numerical.

On the same 256-point Swiss roll, PCA loss at steps 0, 10, 50, 100 and
200 was 0.019653, 0.010961, 0.000812, 0.000219 and 0.000191. T increased
from 0.884606 to 0.887779 and C decreased from 0.981885 to 0.942649.

### Reproduce

Use the raw cache and the previous SNE benchmark outputs.

```bash
python -m pytest -q verification/test_density_loss.py
python benchmarks/benchmark_density.py --raw benchmarks/result/stress/raw --baseline benchmarks/result/sne --output benchmarks/result/density
```

### Five real datasets

Each dataset starts from the saved PCA coordinates with matching row IDs
and labels. We used σ = 0.1, 1,000 full-batch float64 Adam steps at lr 0.1
and four CPU threads. Time excludes input fitting and separate evaluation.
The tables report the final step even when an earlier loss was smaller.

| Dataset | Rows | PCA KL | Step 200 | Step 1,000 | Reduction | Best step | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 2,000 | 0.052244 | 0.001692 | 0.001108 | 97.88% | 967 | 27.80 |
| MNIST | 2,000 | 0.176518 | 0.023692 | 0.016710 | 90.53% | 999 | 28.38 |
| USPS | 2,000 | 0.132494 | 0.006289 | 0.003919 | 97.04% | 905 | 27.97 |
| COIL-20 | 1,000 | 0.155639 | 0.023737 | 0.006749 | 95.66% | 998 | 6.46 |
| Iris | 150 | 0.000329 | 5.88e-9 | 1.03e-7 | 99.97% | 725 | 0.72 |

| Dataset | TopoAE DTM | Trustworthiness at 10 | Continuity at 10 |
| --- | --- | --- | --- |
| Fashion-MNIST | .24819 → .02549 | .91439 → .83082 | .96836 → .85076 |
| MNIST | .46134 → .12985 | .74394 → .66830 | .90889 → .77112 |
| USPS | .41490 → .06073 | .81285 → .73759 | .94308 → .78855 |
| COIL-20 | .47112 → .08158 | .88794 → .81576 | .97154 → .89109 |
| Iris | .01903 → .00039 | .98296 → .95651 | .99082 → .95795 |

The density-optimized layout had the smallest density KL and TopoAE DTM
of the eight layouts per dataset. The other seven were PCA, Stress,
SN-Stress, Pearson, SNE and both t-SNE runs. The two density measures
shared the input and projected resources. All 40 layouts satisfied
DTM² ≤ 2 KL within 1e-14. T and C decreased relative to PCA for all five
real datasets. This observation concerns one sample and start per dataset.

The MNIST layout showed a visible ring. In an exploratory check after
plotting, take the midpoint of a farthest pair and count points at a
radius within 10% of half the diameter. MNIST had 7.00% of rows in this
band at PCA and 45.25% after optimization. This descriptive statistic
depends on the choice of center and band. It does not establish a general
property of the objective.

The Iris loss reached 7.21e-16 at step 725, then rose to 1.03e-7.
Recording the best step alongside the returned step could help evaluate
future stopping rules. On the 2,000-row inputs warm forward and backward
medians were 9.12–10.78 ms and 18.22–19.49 ms. Peak process RSS including
rescoring was about 1.23 GiB.

### Exact counterexample with no nearest-neighbor ties

Take A = (0, 0), B = (1, 0), C = (1, 2), D = (0, 2). Swap B and C in
the projection. Every vertex sees distances 1, 2 and √5, so every mass
is 1/4 for all σ > 0. Density KL and TopoAE DTM are zero. Every nearest
neighbor becomes the farthest, and conversely. Both T and C at k = 1
are zero. The regression test also checks the zero gradient at this fit.

## 2026-12-20 · TopoAE DTM

The experimental `dtm(method="topoae")` loss follows
[Moor et al., density_global](https://github.com/BorgwardtLab/topological-autoencoders/blob/db4069a62693320ff22de3373aed8b28543f50a0/src/evaluation/measures_optimized.py#L209-L221).
It uses the same density shares as the previous KL experiment. The
objective is the full L1 sum ∑ᵢ |qᵢ − pᵢ|. The score and loss are identical
and the optimizer's score key is `distance_to_measure`. The Chazal option
is covered in the following section.

Using the notation from the density KL section, set sᵢ = sign(qᵢ − pᵢ)
with sign(0) = 0. For the independent derivative replace A by

```text
Aᵢⱼ = (∑ₖ qₖ sₖ − sᵢ) Wᵢⱼ / (M σ ∑ₖ rₖ).
```

The same maximum correction and coordinate derivative apply. At equal
shares, zero is the selected absolute-value subgradient. The two sides
can disagree. The test at an exact fit checks both one-sided slopes.
Tied farthest pairs share the maximum derivative equally.

### Rounding at an L1 kink

With identical four-row input and output coordinates (two Gaussian
features, seed 42), a NumPy versus PyTorch reduction difference initially
gave a loss of 1.39e-16 and a largest absolute gradient of 0.1683.
A sign at machine precision can send Adam away from an exact fit.

For |qᵢ − pᵢ| ≤ 8 ε (pᵢ + qᵢ), the implementation rechecks the affected
residuals with the evaluation provider. It forks the fixed input cache
and recomputes the projected shares without changing the last evaluation.
The forward value uses the rechecked residual plus the differentiable
change from the current tensor value. The threshold selects the numerical
path and does not round small errors to zero. This can add a CPU transfer
and an extra distance pass. The check is heuristic and cannot guarantee
identical signs across all backends or representable inputs.

### Verification

| Comparison, maximum absolute error in CPU float64 | Error |
| --- | ---: |
| Nine archived TopoAE examples | 2.22e-16 |
| Small example vs independent score at σ = 0.1 | 0 |
| Small example vs explicit coordinate gradient | 6.25e-17 |
| Central differences of measure(), step 1e-5 | 1.33e-11 |
| Five datasets, initial and final loss vs measure() | 8.33e-17 |
| Five datasets, initial and final loss vs independent sums | 8.33e-17 |
| Five datasets, 28,600 partial derivatives vs explicit gradient | 1.65e-17 |

The dedicated tests passed 21 cases including MPS with one CUDA skip.
Checks cover first and second derivatives on smooth examples at three
bandwidths, kinks, tiny nonzero differences, ties, extreme units,
geodesic inputs, duplicates, history and unsupported options. The full
suite passed 1,581 tests with 44 skips (CUDA, MLX and legacy SnC).
Ruff, Black and strict MkDocs passed. The gradient checks are numerical.

On the 256-point Swiss roll, DTM at steps 0, 10, 50, 100 and 200 was
0.152103, 0.093520, 0.019097, 0.011521 and 0.011099. T improved from
0.884606 to 0.893274. C fell from 0.981885 to 0.946901.

### Reproduce

Use the raw cache and the preceding density KL outputs.

```bash
python -m pytest -q verification/test_topoae_loss.py
python benchmarks/benchmark_density.py --objective topoae --raw benchmarks/result/stress/raw --baseline benchmarks/result/density --output benchmarks/result/dtm-topoae
```

### Five real datasets

Both density objectives used the same saved PCA, σ = 0.1 and 1,000
CPU float64 Adam steps at lr 0.1 with four threads. Row IDs and labels
were verified. Scores below are DTM for each layout. The KL column
rescores the previous KL-optimized layout using DTM. Timings cover
L1 optimization after input fitting and exclude independent rescoring.

| Dataset | Rows | PCA | KL at 1,000 | L1 at 200 | L1 at 1,000 | Reduction vs PCA | Best L1 step | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 2,000 | .248188 | .025491 | .027218 | .022490 | 90.94% | 1,000 | 28.56 |
| MNIST | 2,000 | .461340 | .129847 | .156333 | .131269 | 71.55% | 969 | 28.54 |
| USPS | 2,000 | .414895 | .060732 | .083555 | .055463 | 86.63% | 999 | 28.45 |
| COIL-20 | 1,000 | .471122 | .081578 | .095070 | .071363 | 84.85% | 987 | 6.40 |
| Iris | 150 | .019027 | .000387 | .003156 | .002251 | 88.17% | 969 | 0.66 |

| Dataset | PCA T / C | KL T / C | L1 T / C |
| --- | --- | --- | --- |
| Fashion-MNIST | .91439 / .96836 | .83082 / .85076 | .85918 / .87817 |
| MNIST | .74394 / .90889 | .66830 / .77112 | .68936 / .78792 |
| USPS | .81285 / .94308 | .73759 / .78855 | .76312 / .81606 |
| COIL-20 | .88794 / .97154 | .81576 / .89109 | .82928 / .90099 |
| Iris | .98296 / .99082 | .95651 / .95795 | .94092 / .94947 |

At k = 10, L1 improved T and C over density KL on all four image
datasets. Both were lower than PCA on every real dataset. The ring
pattern persisted. Using the previous descriptive radial band, 35.15%
of MNIST rows fell in the band after L1 optimization, compared with
45.25% for KL and 7.00% for PCA. This is a single sample and start.
All 45 layouts satisfied DTM² ≤ 2 KL within 1e-14. The evaluator shared
both density vectors across KL and DTM.

For the three 2,000-row inputs warm median forward and backward times
were 9.19–9.51 ms and 18.27–19.20 ms. Peak process RSS including
rescoring was about 1.23 GiB.

### Exploratory learning-rate restarts

MNIST and Iris had lower DTM after the KL run than after the L1 run.
To check sensitivity to update size, start two fresh Adam optimizers
from each L1 step-1,000 layout. Run each for 200 additional updates and
rescore the final coordinates. Both arms reset optimizer state.

| Dataset | Initial DTM | lr 0.1 | lr 0.01 | Last 50 steps SD, 0.1 / 0.01 |
| --- | ---: | ---: | ---: | --- |
| Fashion-MNIST | .022490 | .022158 | .019978 | 1.04e-4 / 3.13e-5 |
| MNIST | .131269 | .148372 | .125152 | 8.82e-4 / 8.60e-5 |
| USPS | .055463 | .067182 | .052240 | 2.06e-3 / 2.95e-4 |
| COIL-20 | .071363 | .071806 | .068726 | 3.31e-4 / 7.43e-5 |
| Iris | .002251 | .002273 | .000324 | 2.00e-4 / 1.86e-5 |

The smaller rate lowered final DTM and the last 50 steps' standard
deviation in every pair. This motivates testing learning-rate decay.
The last 50 values also reflect trends. The experiment gives no optimal
initial rate and does not compare a continuous schedule to a restart.
The public optimizer defaults and return policy are unchanged.

## 2026-12-20 · Chazal DTM

### Objective and independent derivative

The pointwise distances follow Chazal, Cohen-Steiner and Mérigot,
Definition 3.2. ZADU compares the two [normalized profiles](../docs/measures/distance-to-measure.md#chazal-comparison)
using mean absolute error. The loss, optimization history and
`distance_to_measure` score use this same quantity. The original profile
comes from the planned resource for the chosen mass. Projected membership
is recomputed at each step, including self and duplicates.

Let t = n × mass, Sᵢⱼ = ‖yᵢ − yⱼ‖², M = max S and p be the fixed original
profile. In each row give weight 1 to entries strictly below the cutoff,
split the remaining weight equally among all entries at the cutoff and
give weight 0 to larger entries. These weights aᵢⱼ sum to t. At an integral
cutoff the last included distance sets the boundary. The independent
reference uses the first excluded distance, which gives the same weights
whether or not a tie straddles the boundary.

```text
qᵢ = √(∑ⱼ aᵢⱼ Sᵢⱼ / (t M))
L = meanᵢ |qᵢ − pᵢ|
Aᵢⱼ = sign(qᵢ − pᵢ) aᵢⱼ / (2 n t M qᵢ)   if qᵢ > 0, else 0
F = {(i,j) with Sᵢⱼ = M}
Bᵢⱼ = Aᵢⱼ − 1[(i,j) in F] ∑ᵤᵥ Aᵤᵥ Sᵤᵥ / (M |F|)
∂L/∂yᵢ = 2 ∑ⱼ (Bᵢⱼ + Bⱼᵢ)(yᵢ − yⱼ)
```

This derivative holds on smooth branches. The conventions at kinks
include sign(0) = 0, a zero derivative for zero radii and equal shares
for tied farthest pairs. An exact tie in the working precision defines
a tie for training. At mass 0.5 the tetrahedron projected onto two pairs
of coincident points reaches 1/√2 with a zero selected gradient. A
noncollapsed start alone cannot guarantee progress.

The [reference](chazal_reference.py) uses SciPy squared distances,
decimal mass arithmetic, a full NumPy sort and the explicit derivative.
The PyTorch path selects a cutoff and differentiates the weighted
distances and maximum. It uses no smooth approximation of the ordering.
Values close to the absolute-value kink are checked against the evaluation
provider. The zero-radius path also handles a short pair of length 1e-250
alongside a diameter of 1. Repeating the three Iris runs after this
underflow safeguard reproduced all coordinates and histories exactly.

### Numerical checks

| Maximum absolute error in CPU float64 | Value |
| --- | ---: |
| Five archived Chazal examples | 1.11e-16 |
| Explicit gradient on 8 rows at masses .18, .25, .45, .99 | 1.39e-17 |
| Central differences of measure() at step 1e-5 on the same inputs | 1.05e-11 |
| Loss vs independent score at 30 real-data endpoints | 5.55e-17 |
| Loss vs measure() at the same endpoints | 5.55e-17 |
| Autograd vs explicit gradient, 85,800 components | 2.08e-17 |

Each real-data endpoint check used the initial or final coordinates
at the training mass. Tests also cover second derivatives on smooth
branches, tied neighborhoods under permutation, fractional and decimal
cutoffs, equality, extreme units and backpropagation to an encoder
on CPU and Apple MPS. CUDA was unavailable.

On the 256-row Swiss roll (seed 42, noise 0.1) after 200 steps from PCA,
the scores went from .019219 to .003433 at .01, .065485 to .017330 at
.1 and .078167 to .004275 at .5.

### Five real datasets at three masses

Training used the same saved two-dimensional PCA per dataset for all
three runs. Row IDs and labels matched the previous TopoAE experiment.
There were 2,000 rows per digit or clothing dataset, 1,000 for COIL-20
and 150 for Iris. Each run used 1,000 Adam steps at lr 0.1, CPU float64,
four threads and PyTorch 2.14.1. Each final layout was independently
rescored at all three masses and at k = 10 for T and C.

PCA and reduction refer to the training mass. Each of the next three
score columns uses its own evaluation mass. Compare rows within a
column. The last iterate is returned even if an earlier step scored
better. Seconds cover optimization after input fitting. The full
benchmark took 331 s including rescoring, with peak RSS of 1.30 GiB.

| Dataset | Train mass | PCA | Score .01 | Score .1 | Score .5 | Reduction | T / C | Best step | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Fashion-MNIST | 0.01 | 0.225447 | 0.206785 | 0.214222 | 0.157797 | 8.28% | 0.9042 / 0.9515 | 923 | 30.90 |
| Fashion-MNIST | 0.1 | 0.247487 | 0.243583 | 0.191142 | 0.152979 | 22.77% | 0.8791 / 0.8889 | 1000 | 30.38 |
| Fashion-MNIST | 0.5 | 0.202752 | 0.241881 | 0.282244 | 0.065553 | 67.67% | 0.8395 / 0.8492 | 139 | 31.77 |
| MNIST | 0.01 | 0.376596 | 0.357315 | 0.389713 | 0.304038 | 5.12% | 0.7377 / 0.8900 | 642 | 33.18 |
| MNIST | 0.1 | 0.426742 | 0.394103 | 0.364834 | 0.289430 | 14.51% | 0.7222 / 0.8349 | 999 | 29.44 |
| MNIST | 0.5 | 0.390812 | 0.395298 | 0.453887 | 0.275736 | 29.45% | 0.7050 / 0.7687 | 108 | 30.59 |
| USPS | 0.01 | 0.213586 | 0.194676 | 0.220613 | 0.162212 | 8.85% | 0.7987 / 0.9076 | 965 | 32.58 |
| USPS | 0.1 | 0.256766 | 0.231330 | 0.196435 | 0.151110 | 23.50% | 0.7857 / 0.8483 | 1000 | 31.12 |
| USPS | 0.5 | 0.236263 | 0.229171 | 0.280716 | 0.120562 | 48.97% | 0.7786 / 0.8092 | 204 | 31.36 |
| COIL-20 | 0.01 | 0.216990 | 0.191467 | 0.282994 | 0.252484 | 11.76% | 0.8584 / 0.9467 | 983 | 5.82 |
| COIL-20 | 0.1 | 0.325233 | 0.234404 | 0.249122 | 0.212754 | 23.40% | 0.8545 / 0.9173 | 980 | 5.85 |
| COIL-20 | 0.5 | 0.282531 | 0.230610 | 0.370154 | 0.140324 | 50.33% | 0.8413 / 0.9022 | 1000 | 6.24 |
| Iris | 0.01 | 0.010570 | 0.001439 | 0.019674 | 0.049097 | 86.38% | 0.8861 / 0.8771 | 997 | 0.72 |
| Iris | 0.1 | 0.020268 | 0.009822 | 0.000652 | 0.043448 | 96.78% | 0.9370 / 0.9369 | 925 | 0.34 |
| Iris | 0.5 | 0.011558 | 0.013151 | 0.025157 | 0.000901 | 92.20% | 0.9565 / 0.9578 | 881 | 0.34 |

The matching training mass produced the lowest error among the three
trained layouts in all 15 comparisons. Both T and C fell relative to PCA
in every run. On the four image datasets, training at .01 improved all
three scores. Training at .5 worsened both smaller-mass scores on all
five datasets. Iris at .01 used only 1.5 units of mass, including self.
Its .5 score rose from .011558 to .049097.

Small-mass image layouts showed dense groups on a regular grid.
For a descriptive check, count rows whose closest other point lies
strictly within 0.001 times that layout's diameter. The fractions for PCA
and mass .01 were 2.35% and 92.25% on Fashion-MNIST, 2.45% and 92.25%
on MNIST, 4.00% and 90.15% on USPS and 4.00% and 92.20% on COIL-20.
There were no exact duplicates in these image layouts. The threshold
was chosen after inspecting the plots. This pattern concerns one
sample and initialization per dataset.

At mass .5 the best MNIST score was .121503 at step 108 and the final
score was .275736. Fashion-MNIST and USPS also ended above their
step-200 scores. These runs motivate testing optional best-iterate
tracking and learning-rate decay separately. The optimizer still
returns the last iterate at the requested learning rate.

### Reproduce

```bash
python -m pytest -q verification/test_chazal_loss.py
python benchmarks/benchmark_chazal.py --raw benchmarks/result/stress/raw --baseline benchmarks/result/dtm-topoae --output benchmarks/result/chazal --datasets iris coil20 fashion mnist usps
```

The benchmark writes per-dataset scores to JSON and saves coordinates,
labels, row IDs and all 1,001 history entries per run in NPZ files.

## 2026-12-20 · Fixed-label Silhouette

### Objective

For a single `ivm` specification with `measure="silhouette"`, pass
`label=` to both `loss()` and `optimize()`. The [existing evaluator](../docs/measures/internal-validation-measure.md)
follows Rousseeuw (1987), section 2. Minimize L = 1 − S, where S is
mean Silhouette. Both quantities appear in the optimizer history.
Labels stay fixed and include −1 as a class. A caller can supply a
different partition on the next call. The original coordinates can
initialize the optimization but have no role in this loss.

Let a be a row's mean distance to the other members of its own class,
b the minimum mean distance to a rival class, and m = max(a,b).
For a nonsingleton with m > 0, the row contributes (1 − (b − a)/m)/n
to the loss. Differentiating on either side of a = b gives

```text
∂Lᵢ/∂a =  b / (n m²)
∂Lᵢ/∂b = −a / (n m²)
```

These derivatives agree at a = b > 0. Masking the row there would
erase a valid gradient. [The independent derivative](silhouette_reference.py)
distributes the first term among other members of the class and the
second equally among tied rival classes, then among their members.
For each directed distance the gradient contributions at the two
endpoints are equal and opposite. A singleton or m = 0 has no direct
derivative. Its coordinate can still affect other rows. At zero distance
the selected derivative is zero. No smoothing or distance floor is used.

The computation uses O(n²d) arithmetic for d projected coordinates and
stores full pair arrays for autograd. Each dimension can add O(n²)
saved values. A binary unit protects ordinary distance calculations.
If one unit would lose short pairs, use separate row units and bound
noncompetitive rival distances. The mixed-exponent forward check includes
the smallest positive and largest finite float64 values in one layout.
Derivatives at that scale can exceed the output dtype. The optimizer
checks gradient finiteness before every step.

### Validation

| Maximum absolute error in CPU float64 | Value |
| --- | ---: |
| 15 archived Silhouette cases including the 12 Lean endpoint examples | 1.11e-16 |
| Explicit gradient on 9 rows | 2.78e-17 |
| Central differences of 1 − measure() with step 1e-5 | 2.84e-11 |
| Recovered score vs measure() at 10 real-data endpoints | 2.22e-16 |
| Recovered score vs independent class means at the same endpoints | 4.44e-16 |
| Autograd vs independent gradient, 28,600 components | 5.21e-18 |

Tests cover smooth first and second derivatives, rival ties, one-sided
slopes, equal positive means, singleton classes, duplicates, collapse,
large translations, class counts, label replacement, string labels,
history and backpropagation through a linear encoder on CPU and Apple
MPS. CUDA was unavailable. The all-coincident layout scores zero with a
zero selected gradient. The optimizer rejects a fully collapsed start.

On a 256-point Swiss roll (seed 42, noise .1), assign classes by
quartiles of the roll parameter. Starting from two-dimensional PCA, S
at steps 0, 10, 50, 100 and 200 was .12890, .22792, .65231, .96206 and
.99918. Trustworthiness and Continuity at k = 10 went from .88461 /
.98189 to .72182 / .84607.

### Five real datasets

Each run used the same saved PCA and verified labels and row IDs as
the Stress benchmark. Run 1,000 full-batch Adam updates at lr .1,
CPU float64, four threads, PyTorch 2.14.1. Report the last update.
The table reports within-class scatter divided by total scatter (W/T).
Both use sums of squared Euclidean distances, to each class centroid
and the grand mean respectively. This ratio is invariant to uniform
rescaling. The benchmark also saves both unnormalized sums divided by n.

| Dataset | Rows | Classes | PCA S | S at 200 | Final S | PCA W/T | Final W/T | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 2,000 | 10 | −.03660 | .99777 | .99832 | .36356 | 8.83e-7 | 26.21 |
| MNIST | 2,000 | 10 | .01801 | .99641 | .99734 | .38661 | 2.28e-6 | 26.67 |
| USPS | 2,000 | 10 | .06548 | .99615 | .99721 | .32259 | 2.61e-6 | 28.23 |
| COIL-20 | 1,000 | 20 | .01035 | .89899 | .99902 | .17795 | 9.78e-8 | 7.07 |
| Iris | 150 | 3 | .53439 | .99738 | .99743 | .11320 | 6.08e-6 | .77 |

Seconds cover optimization. The final run took 98.91 seconds including
evaluation, with peak RSS of 1.03 GiB. Median warm forward and backward
times on 2,000 rows were 7.55–7.91 and 18.63–19.30 ms over ten calls.
All five reruns reproduced the exact coordinates and histories from the
initial experiment after adding the mixed-exponent safeguard.

### What remains of the neighborhoods?

In addition to full-data T and C, restrict the neighbor search in
each space to the same class, exclude self and break distance ties
by row index. Average the fraction of the original ten nearest neighbors
retained in projection across observations. For a class of size g,
drawing ten distinct other members uniformly gives expected retention
10/(g − 1). The last column averages this expectation over rows.

| Dataset | PCA T / C | Final T / C | PCA retention | Final retention | Random expectation |
| --- | --- | --- | ---: | ---: | ---: |
| Fashion-MNIST | .91439 / .96836 | .78265 / .86746 | 30.16% | 4.87% | 5.03% |
| MNIST | .74394 / .90889 | .73494 / .88513 | 20.12% | 5.03% | 5.03% |
| USPS | .81285 / .94308 | .78071 / .89873 | 25.42% | 4.83% | 5.03% |
| COIL-20 | .88794 / .97154 | .86427 / .95319 | 56.33% | 20.24% | 20.41% |
| Iris | .98296 / .99082 | .84019 / .85048 | 75.87% | 21.33% | 20.41% |

All five layouts exceeded .997 Silhouette. Within-class retention ended
within one percentage point of the random expectation in every case.
All image coordinates remained distinct, despite visually overlapping
within classes. Iris retained the original pair of coincident points.
These descriptive comparisons use a single sample and start per dataset.
Repeated runs check reproducibility. They provide no independent evidence
of generalization. The labels used for scoring also drove optimization.

### Reproduce

```bash
python -m pytest -q verification/test_silhouette_loss.py
python benchmarks/benchmark_silhouette.py --baseline benchmarks/result/stress --output benchmarks/result/silhouette --datasets iris coil20 fashion mnist usps
```

## 2026-12-20 · Fixed-label Caliński–Harabasz

### Objective and independent checks

Use a single `ivm` specification with `measure="calinski_harabasz"` and
the same `label=` interface as Silhouette. Let W, B and T = W + B denote
within-class, between-class and total scatter. With n points, g classes
and c = (n − g)/(g − 1), the [original score](../docs/measures/internal-validation-measure.md#calinski-harabasz)
is c B/W. For fixed labels minimize the following decreasing transform.

```text
L = W / T = c / (c + CH)
∂L/∂yᵢ = 2 [(yᵢ − μ_class(i)) − L (yᵢ − μ)] / T
```

The derivative follows because deviations sum to zero about each mean.
The approved transform removes the class-count factor from the loss.
The [training implementation](../src/zadu/_ivm_loss.py) subtracts one
member of each class before computing its mean offset. This keeps small
within-class differences visible and gives exactly zero offsets for
identical members. The original CH history uses B and W directly, since
a tiny positive B can disappear when reconstructing CH from a rounded
loss of 1. Both the start and last update are recorded.

Training encodes fixed labels once per optimization, then uses O(nd)
arithmetic and storage per update for d coordinates. No distance matrix
is needed. At B = 0 and W > 0 the loss is 1 and the gradient vanishes.
W = 0 raises ValueError, even if classes occupy distinct locations.
There is no denominator floor. Positive scatter or loss rounding to
zero raises FloatingPointError. A nonfinite CH history value raises
OverflowError. Evaluation through measure() retains exact binary64
scatter accumulation.

The [independent reference](ch_reference.py) sums unordered squared
pair distances divided by group size within each class and across
the full sample. It uses the explicit gradient above. The real-data
checks used four layouts per dataset (PCA, saved Silhouette, final CH
and the replayed best CH step). On COIL-20 the best step was the last.
The score history was checked against measure() at the start, best
step and end. All 5,005 history entries also passed the transform check
at relative tolerance 1e-12.

| Check | Maximum absolute error unless specified |
| --- | ---: |
| Loss from four archived scores including Table II and large translation | 5.55e-17 |
| Explicit gradient on 9 rows | 2.78e-17 |
| Central differences of transformed measure(), step 1e-5 | 5.12e-12 |
| Real-data loss vs independent pair sums | 1.11e-16 |
| Real-data gradient, 57,200 coordinate components | 3.48e-17 |
| CH history vs measure(), relative error | 4.66e-16 |

Tests include singleton classes, −1 and string labels, changing labels,
rotations and translations, extreme units, underflow, exact collapse,
near-zero B, first and second derivatives, and CPU and MPS encoder
gradients. CUDA was unavailable. On the preceding 256-point Swiss roll
with four fixed angle quartiles, loss at steps 0, 10, 50, 100 and 200
was .52528, .41286, .11674, .01007 and 1.10e-5. CH increased from 75.91
to 7.62e6, while T / C went from .88461 / .98189 to .82321 / .87682.

### Five real datasets and cross-evaluation

Reused the same rows, labels and two-dimensional PCA, checked against
both saved controls. Each objective ran separately for 1,000 full-batch
CPU float64 Adam steps at lr 0.1 with four threads and PyTorch 2.14.1.
All comparisons use the last step. S denotes mean Silhouette. The two
middle CH columns evaluate both trained layouts with the same CH scorer.

| Dataset | PCA CH | CH after S | CH after CH | S after S | S after CH | Final CH loss | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 387.06 | 2.51e8 | 1.45e11 | .998324 | .999984 | 1.52e-9 | .21 |
| MNIST | 350.81 | 9.68e7 | 7.72e10 | .997345 | .999890 | 2.87e-9 | .21 |
| USPS | 464.32 | 8.48e7 | 4.80e11 | .997211 | .999992 | 4.60e-10 | .22 |
| COIL-20 | 238.27 | 5.27e8 | 2.54e11 | .999019 | .999993 | 2.03e-10 | .14 |
| Iris | 575.81 | 1.21e7 | 3.08e8 | .997432 | .999877 | 2.39e-7 | .62 |

Seconds cover CH optimization, including first-use setup on Iris.
For 2,000 rows, median warm forward / backward took .138–.191 ms /
.072–.075 ms over ten calls. The complete benchmark including independent
rescoring took 14.34 s with peak RSS .89 GiB.

The retention columns compare the ten closest other members of the
same class against the original data. Use the same row-index tie policy
and sample weighting as above. T and C use all classes with k = 10.

| Dataset | T / C after S | T / C after CH | PCA retention | After S | After CH | Random expectation |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Fashion-MNIST | .78265 / .86746 | .84485 / .89344 | 30.16% | 4.87% | 13.96% | 5.03% |
| MNIST | .73494 / .88513 | .76631 / .88894 | 20.12% | 5.03% | 8.335% | 5.03% |
| USPS | .78071 / .89873 | .79505 / .91227 | 25.42% | 4.825% | 9.20% | 5.03% |
| COIL-20 | .86427 / .95319 | .90756 / .96641 | 56.33% | 20.24% | 44.24% | 20.41% |
| Iris | .84019 / .85048 | .85128 / .86992 | 75.87% | 21.33% | 26.73% | 20.41% |

CH refinement gave higher CH, S, T, C and retention than Silhouette
refinement on all five inputs. Both reduced retention relative to PCA.
All three 2,000-row inputs and COIL-20 retained distinct coordinates
at the end. Tight visual overlap can coexist with different local
orders. These are descriptive results for one sample, start, step
budget and learning rate per dataset, with labels used in training.

### Near-collapse sensitivity

Four runs reached their best CH before the last step. Replaying Iris
through step 783 yielded 20 distinct coordinates and CH 3.97e34,
confirmed by measure(). Step 1,000 yielded 149 distinct coordinates
and CH 3.08e8. A preliminary version without the second centering of
the class centers also finished near 4e34. The reported results all
use the final implementation.

Rerunning the same order reproduced all five coordinate arrays and
histories exactly. For each dataset also apply five permutations from
NumPy default_rng with seeds 0 through 4 to both PCA rows and labels.
Undo the permutation before comparing gradients and scoring. Across
these runs the initial gradients differed by at most 5.55e-17 per
component. Iris ended between 2.06e8 and 6.48e8 CH, while S ranged
from .999856 to .999900. Very small W makes CH sensitive to numerical
differences over many optimizer steps. The experiment leaves the
learning rate and last-iterate return policy unchanged.

### Reproduce

```bash
python -m pytest -q verification/test_ch_loss.py
python benchmarks/benchmark_ch.py --baseline benchmarks/result/stress --silhouette benchmarks/result/silhouette --output benchmarks/result/ch --datasets iris coil20 fashion mnist usps
```

## 2026-12-20 · Fixed-label Davies–Bouldin

### Objective and independent derivative

For one `ivm` specification with `measure="davies_bouldin"`, minimize the
[existing DB score](../docs/measures/internal-validation-measure.md#experimental-db-refinement)
directly. The optimizer returns identical `loss` and `davies_bouldin`
histories. Only the projected coordinates and supplied labels affect the
score. The defaults are p = 2 for center distances and q = 1 for the
power mean of Euclidean radii. All classes have equal weight, including
singletons. Labels stay fixed and −1 is a class.

For member x of class i, let u = x − μᵢ and r = ‖u‖₂. Denote class size
by nᵢ, scatter by Sᵢ, center difference by z = μᵢ − μⱼ and distance by
D = ‖z‖ₚ. For positive radii and distinct centers use

```text
a(x) = (r / Sᵢ)^(q−1) u / (nᵢ r)
∂Sᵢ/∂x = a(x) − meanᵢ a
Rᵢⱼ = (Sᵢ + Sⱼ) / D
∂Rᵢⱼ/∂x = [∂Sᵢ/∂x − Rᵢⱼ sign(z) (|z| / D)^(p−1) / nᵢ] / D
```

For members of j the center term changes sign. The [independent
reference](db_reference.py) enumerates rivals, distributes each class's
vote over all maximizing rivals, and accumulates the two endpoint
derivatives. The [PyTorch implementation](../src/zadu/_db_loss.py) uses
amax with no smoothing. At p = 1 choose sign(0) = 0. For q ≥ 1 use a
zero radial contribution at r = 0. A fully collapsed class has a zero
selected scatter derivative, including for q < 1. Its centroid can still
move through the separation term.

For 0 < q < 1 a zero radius with positive class scatter has a singular
derivative. Loss and optimization raise ValueError. For example, on
(0, 2, 4) and (10, 11, 12) with q = .5 the evaluator still returns
4/27. Coincident centers invalidate the score itself. When cancellation
might change these decisions, recompute affected differences with
rational sums on CPU while preserving the original Jacobian. This can
require a device transfer. No distance floor is added.

The usual cost per step is O(nd + g²d) for n rows, g classes and d
coordinates. The optimizer encodes the labels once. Scaling by maxima
protects norm powers, with expm1/log1p for small q. For exponents above
the square root of the dtype maximum, the power mean or norm uses its
maximum limit at working precision. For q below the smallest positive
normal value the geometric mean is used on positive radii. Finite
precision still limits the representation of extreme distances and
derivatives. Full-batch optimization rejects nonfinite gradients.

### Numerical checks

| Maximum absolute error | Value |
| --- | ---: |
| Six archived DB fixtures | 4.44e-16 |
| Analytic derivative on 11 rows, five (p, q) pairs | 3.07e-14 |
| Central differences of measure() with step 1e-6 | 2.57e-10 |
| Real-data loss vs independent formula | 8.88e-15 |
| Real-data loss vs measure() | 2.49e-14 |
| Explicit gradient vs autograd, 71,500 components | 2.79e-14 |

The five pairs were (2, 1), (1, 2), (3.5, 1.5), (1.5, .5) and
(2, .01). Tests cover smooth first and second derivatives, competing
rivals with equal scores, one-sided slopes, zero and nearly zero radii,
extreme powers and units, label validation, and backpropagation to an
encoder on CPU and Apple MPS. CUDA was unavailable. The real-data
checks used PCA, saved Silhouette and CH layouts, and the final and
best DB iterates. Fashion-MNIST reached its best DB at the last update.
All five reruns reproduced the exact final coordinates and histories.

On the same 256-row Swiss roll with four angle quartiles, DB at steps
0, 10, 50, 100 and 200 was 1.82934, 1.36773, .61643, .23338 and
.00418. T / C went from .88461 / .98189 to .75074 / .85457.

### Three objectives on five real datasets

Use identical saved PCA starts and verify row IDs and labels. Score all
three trained layouts using the existing evaluator. The main comparison
uses 1,000 full-batch CPU float64 Adam steps, lr .1, four threads and
PyTorch 2.14.1. Report the last update. S denotes Silhouette. S and CH
are maximized and DB is minimized.

| Dataset | Trained on | S | CH | DB | T / C at 10 | Within-class retention at 10 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Fashion-MNIST | S | 0.998324 | 2.505e+08 | 0.0024915 | 0.78265 / 0.86746 | 4.870% |
| Fashion-MNIST | CH | 0.999984 | 1.454e+11 | 0.0000298 | 0.84485 / 0.89344 | 13.960% |
| Fashion-MNIST | DB | 0.997303 | 5.093e+07 | 0.0047001 | 0.79193 / 0.85709 | 5.745% |
| MNIST | S | 0.997345 | 9.681e+07 | 0.0037823 | 0.73494 / 0.88513 | 5.030% |
| MNIST | CH | 0.999890 | 7.717e+10 | 0.0001738 | 0.76631 / 0.88894 | 8.335% |
| MNIST | DB | 0.996295 | 1.176e+07 | 0.0081691 | 0.74159 / 0.88443 | 5.515% |
| USPS | S | 0.997211 | 8.483e+07 | 0.0040932 | 0.78071 / 0.89873 | 4.825% |
| USPS | CH | 0.999992 | 4.803e+11 | 0.0000205 | 0.79505 / 0.91227 | 9.200% |
| USPS | DB | 0.995647 | 2.286e+07 | 0.0088985 | 0.77976 / 0.89944 | 4.950% |
| COIL-20 | S | 0.999019 | 5.274e+08 | 0.0013999 | 0.86427 / 0.95319 | 20.240% |
| COIL-20 | CH | 0.999993 | 2.538e+11 | 0.0000278 | 0.90756 / 0.96641 | 44.240% |
| COIL-20 | DB | 0.998014 | 1.336e+08 | 0.0031975 | 0.86599 / 0.95226 | 21.570% |
| Iris | S | 0.997432 | 1.208e+07 | 0.0037622 | 0.84019 / 0.85048 | 21.333% |
| Iris | CH | 0.999877 | 3.078e+08 | 0.0002436 | 0.85128 / 0.86992 | 26.733% |
| Iris | DB | 0.996085 | 4.681e+06 | 0.0054170 | 0.83615 / 0.85731 | 20.933% |

At this fixed rate, CH refinement achieved the highest S, highest CH
and lowest DB in all five datasets. DB refinement lowered DB by
99.18–99.93% from PCA. It also reduced T, C and within-class retention
from PCA in every dataset. Its retention lay within 1.17 percentage
points of the expected overlap for random same-class neighbors.
Despite visually coincident clusters all image rows remained distinct.
These results describe a single sample and start per dataset. The
labels used for evaluation were also used to train the coordinates.

| Dataset | PCA DB | Step 200 | Best step | Best DB | Final DB | Optimization seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 4.60233 | .067257 | 1,000 | .004700 | .004700 | .31 |
| MNIST | 9.52257 | .189205 | 962 | .003469 | .008169 | .30 |
| USPS | 3.01388 | .008398 | 758 | .005107 | .008899 | .30 |
| COIL-20 | 4.29509 | .479476 | 990 | .003121 | .003198 | .23 |
| Iris | .66303 | .006732 | 960 | .005145 | .005417 | .57 |

Iris includes first-use setup. For 2,000 rows, warm median forward and
backward times were .196–.232 and .103–.105 ms over ten calls. Total
benchmark time including reevaluation was 18.05 s with peak RSS .89 GiB.

### Exploratory learning-rate sensitivity

For DB alone, retain Adam state and the 1,000-update budget. Start at
.1, multiply by .1 just before updates 801 and 901, and report the last
update. In every run the first 801 loss entries (including PCA) were
identical to the fixed-rate run.

| Dataset | Fixed DB | Decayed DB | Fixed / decayed |
| --- | ---: | ---: | ---: |
| Fashion-MNIST | .00470008 | .00006072 | 77.41 |
| MNIST | .00816911 | .00125502 | 6.51 |
| USPS | .00889855 | .00010735 | 82.89 |
| COIL-20 | .00319754 | .00003483 | 91.81 |
| Iris | .00541705 | .00006237 | 86.85 |

On Iris this brought DB below the .00024360 from fixed-rate CH.
The schedule was chosen after seeing the fixed-rate results. Only DB
received this extra experiment. The main comparison cannot establish
a general ordering across optimizers or rates. Public defaults and
last-iterate behavior are unchanged.

### Reproduce

```bash
python -m pytest -q verification/test_db_loss.py
python benchmarks/benchmark_db.py --baseline benchmarks/result/stress --ch benchmarks/result/ch --output benchmarks/result/db --datasets iris coil20 fashion mnist usps
```

## 2026-12-20 · Class Angular Distortion Index

The objective directly refines coordinates with fixed class labels. It
uses the squared cosine differences of Gunaratne, Kobourov and Miller
(2026), [section 3](https://doi.org/10.1111/cgf.70465), with the same
scale and triplet distribution as the selected ZADU score. The unit
scale divides the paper expression by four. A sampled run freezes the
draws and original cosines once, including for a Generator. Separate
calls follow the specification's random stream. With an integer seed,
the runner reuses the most recent sampled target for the same ordered
class blocks, sampling parameters, device and dtype. Changing the label
partition invalidates that target. Unseeded draws and mutable generators
bypass this cache. The exact objective
computes cosine matrices in anchor blocks, excludes the diagonal and
divides by twice the unordered triple count. Large populations use
checkpointing to recompute blocks during backward.

For a nonzero pair of projected rays of lengths r and s, unit directions
u and v, and cosine c, put w = 2(c − cX) / (T D). Here T counts the
triples in use and D is 4 for unit scale or 1 for paper scale. The
endpoint derivatives are w(v − cu)/r and w(u − cv)/s. The anchor gets
the negative sum. A projected zero ray has no unique limiting direction
and raises an error in the differentiable path. Original zero rays use
the configured convention. The scoring implementation is unchanged.

### Checks and data

The checks include all 28 CADI scoring fixtures, coordinate derivatives,
finite differences of the public score, second derivatives, checkpoint
recomputation, extreme scales, mutable generators, and CPU and MPS runs.
CUDA was unavailable. The independent NumPy formula and autograd agreed
to 8.44e-18 maximum absolute error over 28,600 derivative components at
the five PCA starts and five final coordinates. Maximum value error was
2.08e-17. All five final coordinates and 1,001-entry histories replayed
exactly on the same host.

Use the same rows, labels and two-dimensional PCA starts as the DB
benchmark. Run CPU float64 Adam with four Torch threads, 1,000 updates
at 0.1, and 40n uniform draws with replacement (seed 42). For evaluation,
draw another 40n triples with replacement via rejection sampling (seed
43). Exclude every training triple in either endpoint order. Both sets
use the same observations. Independently enumerate the full population
using the cosine law on squared edge lengths. Report the last update.

| Dataset | Full triples | Full PCA | Full final | Full reduction | Training reduction | Unseen reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 358,200,000 | .027986 | .025337 | 9.46% | 53.73% | 11.19% |
| MNIST | 359,186,148 | .047164 | .041767 | 11.44% | 50.00% | 11.55% |
| USPS | 382,379,805 | .034196 | .027198 | 20.46% | 58.71% | 22.06% |
| COIL-20 | 23,275,000 | .025781 | .022649 | 12.15% | 58.15% | 13.55% |
| Iris | 367,500 | .001428 | .001306 | 8.53% | 58.74% | 1.42% |

On the unseen sample CADI refinement yielded the lowest angular loss
among PCA, Silhouette, CH, DB and CADI for each dataset. The training
reductions substantially overstate the improvement in the full mean.
These are single-seed comparisons. Unseen triples test other combinations
of the same points and give no evidence about projecting new observations.

| Dataset | Trustworthiness before → after | Continuity before → after | Within-class neighbor retention before → after |
| --- | ---: | ---: | ---: |
| Fashion-MNIST | .9144 → .8792 | .9684 → .9213 | 30.16% → 16.78% |
| MNIST | .7439 → .7044 | .9089 → .8268 | 20.12% → 10.42% |
| USPS | .8128 → .7847 | .9431 → .8699 | 25.42% → 11.72% |
| COIL-20 | .8879 → .8469 | .9715 → .9204 | 56.33% → 35.66% |
| Iris | .9830 → .9796 | .9908 → .9824 | 75.87% → 70.00% |

All three neighborhood checks use k = 10. All three declined for every
dataset. Angular fidelity alone does not ensure neighborhood preservation.

### Reproduce

```bash
python -m pytest -q verification/test_cadi_loss.py
python -m benchmarks.benchmark_cadi --baseline benchmarks/result/stress --db benchmarks/result/db --output benchmarks/result/cadi --full
```

## 2026-12-20 · Local Procrustes

Use the mean normalized squared residual in Goldberg and Ritov (2009),
[equation 4](https://doi.org/10.1007/s10994-009-5107-9). The existing
original-neighbor resource supplies the k row IDs excluding the anchor.
Index order resolves ties. Label values play no role. Each patch has its
own translation, rotation and possible reflection. Its physical scale
is fixed. The score and loss have the same units.

### Value and first derivative

For centered matrices A and B the numerator is the sum of their squared
Frobenius norms minus twice the nuclear norm of AᵀB. Near cancellation
the implementation forms the aligned residual directly. For wide X
factor Aᵀ = QR once and store Rᵀ. This preserves AAᵀ, the energy and
the singular values of AᵀB up to extra zeros. The original patch cache
uses n × k × min(k, d) scalar entries plus indices, units and energies.
On COIL-20 at k = 20 that is 3.05 MiB of float64 patch coordinates
versus 2,500 MiB without compression. This comparison excludes the
original dataset, transient QR workspace and autograd allocations.

For AᵀB = UΣVᵀ, the contribution before recentering is
2(B − AUVᵀ) / (n ‖A‖²). The envelope derivative holds the optimal fit
fixed during differentiation and recomputes it at every forward pass.
Autograd scatters these derivatives to all participating rows. Repeated
positive singular values require no singular-vector derivatives. At
rank deficiency the selected generalized derivative omits the arbitrary
null-space completion. The cutoff is the largest singular value times
machine epsilon times the larger dimension of the compressed cross-product.
This numerical rank decision affects only the derivative. Higher derivatives
are unsupported. The MPS path runs the small SVD on CPU.

A congruent start can have a roundoff residual near 1e-31. In a separate
identity test with 12 rows and k = 3, Adam amplified that noise to a loss
of .037 after three updates. The optimizer now holds an initial score at
or below (32 × float64 epsilon)² fixed for all requested steps, retaining
the original score. Tests cover a nonzero residual around 1e-18 as well.

### Fixed PCA experiment

Use the same rows and two-dimensional starts as the Stress benchmark.
Run 1,000 full-batch Adam updates at 0.1 in CPU float64 with four Torch
threads. Report the last update. For each k, count rows which never
occur in an original neighbor list. Verify zero initial gradient and
unchanged final coordinates on every such row. The count exactly matched
the number of stationary rows in each run. Scores at different k refer
to different sets of points. Overlap, trustworthiness and continuity
below use a common cutoff of ten. Overlap is the mean fraction of the
ten original neighbors still present in the projected top ten.

| Dataset | k | Uncovered | Procrustes before → after | Drop | Overlap before → after | Trustworthiness before → after | Continuity before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 5 | 307 | 0.6722 → 0.3774 | 43.86% | 13.94% → 4.76% | 0.9144 → 0.8273 | 0.9684 → 0.8931 |
| Fashion-MNIST | 10 | 181 | 0.7350 → 0.5887 | 19.91% | 13.94% → 11.19% | 0.9144 → 0.8570 | 0.9684 → 0.9491 |
| Fashion-MNIST | 20 | 96 | 0.7677 → 0.6712 | 12.56% | 13.94% → 15.05% | 0.9144 → 0.8677 | 0.9684 → 0.9665 |
| Fashion-MNIST | 50 | 29 | 0.7732 → 0.7010 | 9.34% | 13.94% → 17.60% | 0.9144 → 0.8742 | 0.9684 → 0.9729 |
| MNIST | 5 | 96 | 0.7381 → 0.3823 | 48.21% | 8.04% → 2.31% | 0.7439 → 0.6194 | 0.9089 → 0.7480 |
| MNIST | 10 | 28 | 0.7915 → 0.6114 | 22.76% | 8.04% → 5.85% | 0.7439 → 0.6568 | 0.9089 → 0.8696 |
| MNIST | 20 | 4 | 0.8210 → 0.7074 | 13.84% | 8.04% → 8.04% | 0.7439 → 0.6581 | 0.9089 → 0.8942 |
| MNIST | 50 | 1 | 0.8345 → 0.7544 | 9.60% | 8.04% → 10.84% | 0.7439 → 0.6986 | 0.9089 → 0.9100 |
| USPS | 5 | 110 | 0.6259 → 0.3196 | 48.94% | 11.77% → 5.21% | 0.8128 → 0.7342 | 0.9431 → 0.8613 |
| USPS | 10 | 32 | 0.6872 → 0.5212 | 24.16% | 11.77% → 10.66% | 0.8128 → 0.7429 | 0.9431 → 0.9169 |
| USPS | 20 | 8 | 0.7173 → 0.5953 | 17.01% | 11.77% → 15.38% | 0.8128 → 0.7726 | 0.9431 → 0.9424 |
| USPS | 50 | 1 | 0.7238 → 0.6213 | 14.16% | 11.77% → 14.14% | 0.8128 → 0.7811 | 0.9431 → 0.9446 |
| COIL-20 | 5 | 4 | 0.7544 → 0.2208 | 70.73% | 37.57% → 7.65% | 0.8879 → 0.7717 | 0.9715 → 0.8479 |
| COIL-20 | 10 | 1 | 0.7651 → 0.3986 | 47.91% | 37.57% → 16.17% | 0.8879 → 0.7768 | 0.9715 → 0.8985 |
| COIL-20 | 20 | 0 | 0.7715 → 0.5145 | 33.31% | 37.57% → 28.43% | 0.8879 → 0.8009 | 0.9715 → 0.9474 |
| COIL-20 | 50 | 0 | 0.7632 → 0.5813 | 23.83% | 37.57% → 42.65% | 0.8879 → 0.8515 | 0.9715 → 0.9756 |
| Iris | 5 | 5 | 0.2301 → 0.1449 | 37.00% | 73.53% → 72.73% | 0.9830 → 0.9804 | 0.9908 → 0.9867 |
| Iris | 10 | 3 | 0.2918 → 0.2317 | 20.61% | 73.53% → 77.20% | 0.9830 → 0.9822 | 0.9908 → 0.9911 |
| Iris | 20 | 0 | 0.2745 → 0.2378 | 13.35% | 73.53% → 79.07% | 0.9830 → 0.9872 | 0.9908 → 0.9929 |
| Iris | 50 | 0 | 0.1666 → 0.1479 | 11.23% | 73.53% → 76.07% | 0.9830 → 0.9849 | 0.9908 → 0.9923 |

All 20 objective scores decreased. At k = 5, overlap at ten decreased on
all five datasets. At k = 50 it increased on all five, while trustworthiness
still decreased on four. On COIL-20 at k = 5 the local residual fell 70.7%
while overlap at ten fell from 37.57% to 7.65%. Only four rows were
uncovered in this case. This is consistent with the earlier grid witness
showing that local fits alone cannot guarantee preservation of neighbors.
These results cover a single initialization and learning rate.

### Numerical verification

All 20 coordinate arrays and 1,001-entry histories replayed exactly on
the same host. Across 40 endpoints the maximum absolute difference from
the public evaluator was 2.22e-16. An independent, uncompressed NumPy fit
agreed to 1.67e-15 in score and 2.26e-17 over 114,400 derivative components.
The benchmark also ran the original score on each start and endpoint.
CPU float64 and MPS float32 checks passed. CUDA was unavailable.
The first benchmark including evaluation took 129.96 s with a peak
resident size of 1.09 GiB. Optimization time in the benchmark excludes
neighbor construction and the first pass that prepares the QR cache.

### Reproduce

```bash
python -m pytest -q verification/test_proc_loss.py
python -m benchmarks.benchmark_proc --baseline benchmarks/result/stress --output benchmarks/result/proc --datasets iris fashion mnist usps coil20
```

## 2026-12-20 · Non-Metric Stress

For each unordered pair use its original distance u and projected length
v. Let h be the least-squares fit to v subject to the constraints given
by u. A strictly smaller u implies a weakly smaller h. Secondary ties
also impose equality within an original tie. Primary ties leave those
pairs unordered. The default remains secondary.

### Objective and gradient

The loss L = ‖v − h‖² / ‖v‖² is squared Kruskal Stress-1. The public
score and the `non_metric_stress` history use √L. For fixed u each
feasible set is closed and convex. The derivative of squared distance
to this set is 2(v − h), including at pooling boundaries. Division by
the projected energy gives the first derivative

```text
dL/dv = 2 (v − h − Lv) / ‖v‖².
```

Holding h fixed during backpropagation gives this derivative. Holding
the denominator fixed would introduce a spurious derivative of 2L
along a uniform change of scale. For X = (0, 1, 2), Y = (0, 1, 3) the
secondary loss is 1/28 and the coordinate gradient is (18, −27, 9)/196.
Primary loss and gradient are zero. The squared form avoids taking the
derivative of a square root at zero residual.

Use the planned original pair order, preserving exact computed ties.
Each forward pass runs the compensated PAVA block merge used by the
evaluator. Primary ties are sorted again by current projected length
inside each original tie group, carrying pair indices. The fitted levels
are scattered back into condensed pair order. The CPU fit costs O(m)
after ordering for m = n(n−1)/2. Primary sorting can add O(m log m)
in the worst case. Training uses an in-memory order and quadratic pair
storage. Device transfers are required outside CPU. PyTorch propagates
the distance derivative, selecting zero through a coincident pair.
A fully collapsed space is undefined. Higher derivatives are unsupported.

### Experiment

Use the saved two-dimensional PCA starts and rows from the Stress
benchmark. Run 1,000 full-batch Adam updates at 0.1 in CPU float64 with
two Torch threads. Both policies start at the same coordinates.
Reevaluate the last update under both policies and check the remaining
metrics at the same coordinates. Trustworthiness and continuity use
k = 10. The tie fraction counts pairs belonging to groups of size ≥ 2.

| Data | Tied pairs | Training policy | Score before → after | Drop | Stress before → after | SN-Stress before → after | Spearman before → after | Trustworthiness before → after | Continuity before → after |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 1.6754% | secondary | 0.204797 → 0.143635 | 29.86% | 0.3864 → 0.4084 | 0.2710 → 0.2608 | 0.8775 → 0.9436 | 0.9144 → 0.9203 | 0.9684 → 0.9671 |
| Fashion-MNIST | 1.6754% | primary | 0.204797 → 0.143635 | 29.86% | 0.3864 → 0.4084 | 0.2710 → 0.2608 | 0.8775 → 0.9436 | 0.9144 → 0.9202 | 0.9684 → 0.9671 |
| MNIST | 5.3125% | secondary | 0.383269 → 0.286203 | 25.33% | 0.6393 → 0.5983 | 0.4021 → 0.3930 | 0.5013 → 0.7972 | 0.7439 → 0.7942 | 0.9089 → 0.9116 |
| MNIST | 5.3125% | primary | 0.383269 → 0.286203 | 25.33% | 0.6393 → 0.5983 | 0.4021 → 0.3930 | 0.5013 → 0.7972 | 0.7439 → 0.7942 | 0.9089 → 0.9116 |
| USPS | 0.0000% | secondary | 0.315013 → 0.223864 | 28.93% | 0.4875 → 0.4558 | 0.3552 → 0.3293 | 0.6822 → 0.8737 | 0.8128 → 0.8539 | 0.9431 → 0.9373 |
| USPS | 0.0000% | primary | 0.315013 → 0.223864 | 28.93% | 0.4875 → 0.4558 | 0.3552 → 0.3293 | 0.6822 → 0.8737 | 0.8128 → 0.8539 | 0.9431 → 0.9373 |
| COIL-20 | 0.0012% | secondary | 0.279324 → 0.194816 | 30.25% | 0.4643 → 0.4927 | 0.3487 → 0.3122 | 0.7988 → 0.8964 | 0.8879 → 0.9066 | 0.9715 → 0.9640 |
| COIL-20 | 0.0012% | primary | 0.279324 → 0.194816 | 30.25% | 0.4643 → 0.4927 | 0.3487 → 0.3122 | 0.7988 → 0.8964 | 0.8879 → 0.9066 | 0.9715 → 0.9640 |
| Iris | 73.4944% | secondary | 0.030278 → 0.025717 | 15.06% | 0.0418 → 0.0434 | 0.0405 → 0.0383 | 0.9958 → 0.9971 | 0.9830 → 0.9851 | 0.9908 → 0.9916 |
| Iris | 73.4944% | primary | 0.030170 → 0.025592 | 15.17% | 0.0418 → 0.0435 | 0.0405 → 0.0384 | 0.9958 → 0.9971 | 0.9830 → 0.9849 | 0.9908 → 0.9916 |

All ten real runs improved their own score, SN-Stress, Spearman and
trustworthiness. Ordinary Stress increased on Fashion-MNIST, COIL-20
and Iris for both policies. Continuity decreased on Fashion-MNIST, USPS
and COIL-20 for both. Scale changes affect ordinary Stress even though
uniform scaling preserves the non-metric score. The two policies produced
identical histories and coordinates on USPS and COIL-20. The latter had
six pairs in ties. The comparisons use one fixed start per dataset.

### Tie-heavy controls

- Stretch a 12 × 12 planar integer grid horizontally by 0.2%. Every pair
  belongs to a tie in the original space. All strict original orderings
  still hold. Primary starts at zero and the coordinates stay fixed.
  Secondary falls from .000678 to .000381. A separate public evaluation
  at step 624 returned 2.89e-16. At step 1,000 with rates .03 and .01
  the final scores were 5.47e-5 and 2.11e-5. Both runs also passed through
  much smaller errors first. This post-hoc check supports evaluating
  best-iterate selection and learning-rate schedules. The public API
  continues to return the last update.
- Project a 6 × 6 × 6 integer cube onto the first two axes of a random
  orthogonal basis (seed 42). Every pair again belongs to a tie.

| Cube layout | Secondary | Primary |
| --- | ---: | ---: |
| Initial | .254252 | .234558 |
| Secondary optimization | .235653 | .217379 |
| Primary optimization | .235935 | .217085 |

### Verification

All 14 final coordinate arrays and all 1,001-entry loss and score
histories replayed exactly on the same host. Across 28 endpoints the
maximum absolute score difference from the public evaluator was
2.22e-16. Independent scikit-learn isotonic fits and a NumPy pairwise
chain rule gave maximum absolute differences of 1.39e-17 in squared
loss and 4.66e-18 across 60,080 derivative components. Additional tests
cover exhaustive partitions on small inputs, finite differences, pooling
boundaries, both sorts, short distances, repeated rows, exact and one-ulp
ties, large offsets, and CPU and MPS gradients. CUDA was unavailable.
With 2,000 observations each optimization took approximately 36–42
seconds on the test host while three benchmark processes ran concurrently.

### Reproduce

```bash
python -m pytest -q verification/test_nm_stress_loss.py
python -m benchmarks.benchmark_nm_stress --baseline benchmarks/result/stress --output benchmarks/result/nm_stress
```

## 2026-12-20 · Trustworthiness and Continuity

### Definition and checks

The training objectives approximate the two normalized penalties. The
evaluation API, including its shared-priority tie calculation, is unchanged.
For each anchor, P is the original positive rank excess and W is original
top-k membership. Under expected ties, average each over its exact rank
interval. Under index ties, use row ID. Let z denote the nonself projected
distances divided by their row RMS, τ the temperature, and b the existing
piecewise maximum per anchor.

```text
a_j = sigmoid((t − z_j)/τ),   sum_j a_j = k
r_j = 1 + sum_{l ≠ j} sigmoid((z_j − z_l)/τ)
L_T = mean_i sum_j P_j a_j / b
L_C = mean_i sum_j W_j max(r_j − k, 0) / b
L_mean = (L_T + L_C)/2
```

The moving threshold is solved by the safeguarded iterations described above. With
w = a(1−a), its derivative with respect to z_j is w_j/sum(w). Thus the
unnormalized T derivative is w_j times (the weighted mean of P minus P_j)
divided by τ. For an active C term, each sigmoid contributes opposite
derivatives to its two distances. The kernel also differentiates the RMS
and uses zero at coincidences and the hinge. Only first derivatives are
supported. The forward pass computes the coordinate derivative on CPU in
float64. Backward multiplies it by the upstream scalar on the input device.

The independent small-array oracle uses Brent's method and a dense comparison
matrix. Checks cover float64 finite differences, scale/translation/orthogonal
invariance, exact limits with untied Y, both k regimes, duplicate points,
mass conservation, cache promotion and CPU/MPS parity. Projected ties remain
symmetric. With X = Y = I₄ and k = 1, exact T and C are 1 while both soft
scores are 0.5. This discrepancy persists as τ approaches zero.

### Controlled experiment

Use the same saved rows and two-dimensional PCA starts as the Stress
benchmark for Iris (150), MNIST (2,000), Fashion-MNIST (2,000) and COIL-20
(1,000). This sweep uses all 1,797 scikit-learn Digits rows with full PCA
instead of the USPS dataset in earlier experiments. Use k = 10, expected
ties and 100 full-batch Adam updates in CPU float64. For comparable step
sizes across datasets, set the benchmark learning rate to 0.03 times the
population standard deviation of the initial coordinate array. Keep it
fixed across all nine conditions for that dataset. The API default learning
rate remains 0.1. Evaluate the final iterate using measure(). All aggregate
scores give each dataset equal weight.

| Objective | τ | Exact T | Exact C | (T + C) / 2 | Both increased vs PCA |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA | — | .87185 | .95802 | .91494 | — |
| T | .02 | .98354 | .94215 | .96285 | 0/5 |
| T | .05 | .98179 | .94120 | .96149 | 0/5 |
| T | .10 | .97272 | .94230 | .95751 | 0/5 |
| C | .02 | .95109 | .98836 | .96973 | 5/5 |
| C | .05 | .95542 | .98769 | .97155 | 5/5 |
| C | .10 | .95889 | .98644 | .97267 | 5/5 |
| Mean | .02 | .98317 | .96904 | .97610 | 5/5 |
| Mean | .05 | .98308 | .96984 | .97646 | 5/5 |
| Mean | .10 | .97813 | .97257 | .97535 | 4/5 |

All 45 training losses fell and each corresponding exact objective improved.
T-only training reduced C in all 15 trials. C-only training improved both
in all 15. With the mean objective only Iris at τ = .10 lost continuity
(.99082 to .99057). The strongest average combined score used the default
mean and .05, just .00036 above mean and .02. One fixed start per dataset
does not establish an optimal temperature.

| Data | T at PCA → mean .05 | C at PCA → mean .05 |
| --- | ---: | ---: |
| Iris | .98296 → .99070 | .99082 → .99270 |
| MNIST | .74394 → .96146 | .90889 → .92743 |
| Fashion-MNIST | .91439 → .98430 | .96836 → .97677 |
| Digits | .83000 → .98669 | .95051 → .97083 |
| COIL-20 | .88794 → .99225 | .97154 → .98147 |

Mean absolute discrepancies between final soft and exact scores over the
15 projections at each temperature were as follows. T was more sensitive
to smoothing in these trials.

| τ | T gap | C gap |
| --- | ---: | ---: |
| .02 | .00875 | .00057 |
| .05 | .02537 | .00297 |
| .10 | .05827 | .01145 |

### Timing and reproduction

On the local Apple Silicon host with PyTorch 2.14.1, four Torch threads
and one BLAS thread, the replay took 78.1 seconds summed over optimize()
calls. Excludes initial ranking, warm-up, data loading and exact rescoring.
The process peak RSS reached 1,028 MiB including datasets and the runtime.
The 2,000-row medians (six runs per objective) were as follows. The warm
forward timing includes computing the first derivative.

| Objective | Forward (ms) | Backward (ms) | 100 steps (s) |
| --- | ---: | ---: | ---: |
| T | 31.21 | .074 | 3.22 |
| C | 18.63 | .060 | 1.99 |
| Mean | 35.64 | .063 | 3.64 |

A complete replay reproduced all 45 coordinate arrays and all 4,545 history
states exactly on this host. Independent reduction of the final hard ranks
agreed with the recorded evaluations within 1e-12, using the public evaluator
for any projected ties. CUDA was unavailable. The measurements cover CPU
training only.

```bash
python -m pytest -q verification/test_tnc_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/tnc
```

## 2026-12-20 · Mean Relative Rank Error

### Loss and gradient

Use the original index order in both directions. The selected rank r
always supplies the denominator. The false loss assigns a projected
position weight A(r,j) − A(r−1,j) to each candidate j, where A is
the row-normalized sigmoid membership with total mass r. The boundary
conditions are A(0,j) = 0 and A(n−1,j) = 1 for nonself candidates.
Let c(r,j) be the absolute difference between original rank and r divided
by r. Accumulate the error using successive differences of A. For the
gradient, the coefficient of A(r,j) is c(r,j) − c(r+1,j) for r < k and
c(k,j) for the last slot. This retains the threshold derivative from T&C
and needs only two membership vectors per worker.

For missing, compute the soft projected rank q only for the original
neighbors and accumulate |q − r| / r. Its derivative with respect to q
is sign(q − r) / r, selecting zero at equality. Both objectives use the
same RMS normalization, temperature and first-order CPU kernel as T&C.
Projected ties are smooth and may disagree with the exact index policy.

The independent small-case oracle uses a linear assignment for the
theoretical divisor, Brent's method for the cutoffs, and a dense comparison
matrix. Tests include both divisors, the negative paper witness, the
two-observation special case, complete rankings, original and projected
ties, finite differences, invariance checks, CPU and MPS. CUDA was unavailable.
A compensated summation retry handles large equal-distance groups when
the ordinary threshold solve stalls.

### Matched PCA experiment

Use the T&C samples, PCA starts, k = 10, 100 Adam steps and 0.03 times
the initial coordinate standard deviation as a fixed learning rate.
Train with theoretical normalization. Evaluate MRRE with index ties
and T&C with expected ties on the final coordinates. Each row gives the
unweighted mean over the five datasets.

| Objective | Temperature | MRRE false | MRRE missing | MRRE average | T | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA | — | .868317 | .961048 | .914682 | .871848 | .958024 |
| False | .02 | .984204 | .948710 | .966457 | .979168 | .943273 |
| False | .05 | .981052 | .945252 | .963152 | .980547 | .940778 |
| False | .10 | .971592 | .944234 | .957913 | .973811 | .941762 |
| Missing | .02 | .954262 | .988595 | .971428 | .952269 | .985698 |
| Missing | .05 | .957225 | .987664 | .972444 | .954630 | .984915 |
| Missing | .10 | .963254 | .986357 | .974806 | .959677 | .983265 |
| Mean | .02 | .984314 | .969878 | .977096 | .979029 | .965378 |
| Mean | .05 | .983541 | .970650 | .977095 | .982229 | .966376 |
| Mean | .10 | .978068 | .972324 | .975196 | .978732 | .968572 |

All 45 training losses decreased and the matching exact objective
improved. Improving a mean can reduce a component. In the mean runs
at .10, MRRE missing decreased on Iris and COIL-20. The near tie between
.02 and .05 across five fixed starts does not identify a universal optimum.

| Temperature | Mean absolute gap for false | Mean absolute gap for missing |
| --- | ---: | ---: |
| .02 | .01105 | .00098 |
| .05 | .03031 | .00431 |
| .10 | .06623 | .01398 |

Gaps compare final soft scores with exact evaluation over 15 embeddings
per temperature. Rechecking all 90 initial and final loss values with
the threshold fallback returned the same values. The checks include all
4,545 history entries. On this Apple Silicon host with CPU float64,
four Torch threads and one BLAS thread, the median warm optimize times
for 2,000 rows were 11.93 s (false), 1.61 s (missing) and 12.56 s (mean).
Timings exclude preparation and rescoring, and include concurrent local
work. Process peak RSS was about 850 MiB including the data and runtime.

```bash
python -m pytest -q verification/test_mrre_loss.py verification/test_tnc_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/mrre --metric mrre
```

## 2026-12-20 · Local Continuity Meta-Criteria

Each row has k units of soft projected membership. Assigning unit cost to
non-neighbors and zero to original neighbors gives the total missing
weight by mass conservation. Divide by k and average across anchors.
This uses the weighted soft top-k derivative from T&C. Only a sparse
original neighbor list is needed. The fixed chance correction appears in
the reported score. For the full neighborhood the computation returns a
differentiable zero, including at a collapsed projection.

An independent missing-weight oracle uses a scalar Brent solve. Tests
cover both small and large neighborhoods, central differences, index ties
in X, soft ties in Y, negative scores, geodesic input, duplicate rows,
CPU and MPS. CUDA was unavailable. Existing T&C and MRRE tests also ran.

### Matched PCA runs

Start at the same two-dimensional PCA coordinates used in the T&C and
MRRE sweeps. Use k = 10, CPU float64, 100 Adam updates and a fixed rate of
0.03 times the initial coordinate standard deviation. Evaluate the final
coordinates with the original LCMC implementation using index ties.

| Dataset | Rows | PCA | τ = .02 | τ = .05 | τ = .10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Iris | 150 | .66822 | .80355 | .75889 | .66622 |
| MNIST | 2,000 | .07540 | .34665 | .37325 | .40415 |
| Fashion-MNIST | 2,000 | .13435 | .46225 | .44840 | .43730 |
| Digits | 1,797 | .11230 | .48152 | .48213 | .50228 |
| COIL-20 | 1,000 | .36569 | .72739 | .69109 | .67769 |
| Mean | | .27119 | .56427 | .55075 | .53753 |

All 15 training losses fell. Exact LCMC rose in 14 cases. Iris at .10
fell by .00200 despite a loss decrease from .59633 to .40604. The mean
absolute gaps between the final soft and exact scores were .05885, .15584
and .28424 at .02, .05 and .10 respectively. These temperatures were
compared on one fixed start per dataset. The default remains .05.

A replay reproduced all 15 final coordinate arrays and 1,515 history
entries for both loss and soft score. Warm optimize calls took 26.54 s in
total, with a median of 2.84 s for 2,000 rows on the local Apple Silicon
host. Timing excludes initial ranking, warm-up and exact evaluation.
Peak process RSS was 938 MiB including data and runtime.

```bash
python -m pytest -q verification/test_lcmc_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/lcmc --metric lcmc
```

## 2026-12-21 · Neighborhood Hit

The loss assigns a unit penalty to projected neighbors of a different
class. The soft top-k weights sum to k, so the mean mismatch fraction
equals one minus soft NH. Labels are fixed per optimization. The kernel
streams mismatch costs and requires no original-space neighbor table.
An independent dense reference sums matching weights with SciPy's Brent
solver. Central differences of that reference check the gradient. Tests
cover class size bounds, label changes, duplicate coordinates, cutoff
ties, constant objectives, invariances, CPU and MPS. CUDA was unavailable.

### Matched PCA runs

Use the same fixed PCA starts as the LCMC runs. Train on all labels with
k = 10, CPU float64, 100 Adam steps and a learning rate of 0.03 times
the initial coordinate standard deviation. The table shows exact NH on
those same observations with index ties. It measures training agreement
and gives no estimate of performance on unseen labels.

| Dataset | Rows | PCA | τ = .02 | τ = .05 | τ = .10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Iris | 150 | .93200 | 1.00000 | 1.00000 | 1.00000 |
| MNIST | 2,000 | .37350 | .91870 | .96060 | .98020 |
| Fashion-MNIST | 2,000 | .44160 | .94930 | .96600 | .98430 |
| Digits | 1,797 | .57084 | .94847 | .97674 | .98520 |
| COIL-20 | 1,000 | .61710 | .94540 | .96760 | .97600 |
| Mean | | .58701 | .95237 | .97419 | .98514 |

All 15 training losses fell and all 15 exact NH scores rose. Mean absolute
soft-to-exact gaps were .00078, .01569 and .05891 by increasing temperature.
A replay reproduced all final coordinates and both histories at all 1,515
states. Warm optimization took 26.31 s in total with a median of 2.80 s
for 2,000 rows on the local Apple Silicon host. Timings exclude warm-up
and exact evaluation. Peak process RSS including data was 1,055 MiB.

To check internal structure, restrict both original and projected candidate
sets to the anchor's class. Average their 10-neighbor overlap fraction over
observations, then equally over datasets. This fell from .41123 for PCA to
.28192, .24364 and .18578 respectively. At each temperature every one of
the 53 class averages fell. These are paired comparisons on one fixed
initialization per dataset. All three Iris runs reached exact NH of 1
before step 20 and continued to change the within-class neighborhoods.

```bash
python -m pytest -q verification/test_nh_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/nh --metric nh
```

## 2026-12-21 · Neighbor Dissimilarity

The objective squares soft ND. Both graphs use the same row RMS units
and temperature. A dense product counts shared membership with the
diagonal excluded. The derivative includes both factors of the product,
the optional undirected union, the moving cutoff and the RMS scale. Equal
positive and negative residual energies receive equal gradient weights.

An independent small reference uses Brent roots and explicit dot sums.
Central differences check both active signs in both graph modes. Tests
also cover the full neighborhood, a positive tie of branch energies,
scale invariance, geodesic input, repeated points, temperature cache
replacement, CPU and MPS. CUDA was unavailable. The four-point example
with entirely changed neighbors and exact ND of zero also reaches zero
in the low-temperature test.

### Exact ND after training

Use the same PCA starts, k = 10, CPU float64, 100 Adam steps and learning
rate of 0.03 times the initial coordinate standard deviation as in the NH
runs. Evaluate with the corresponding binary graph and index ties. Lower
values are better. Compare within each row because ND depends on n and
graph mode.

| Dataset | Graph | PCA | τ = .02 | τ = .05 | τ = .10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Iris | directed | 8.73 | 6.17 | 7.18 | 7.59 |
| Iris | undirected | 12.53 | 8.74 | 10.53 | 11.41 |
| MNIST | directed | 85.14 | 69.10 | 70.74 | 89.21 |
| MNIST | undirected | 109.52 | 122.33 | 117.16 | 111.10 |
| Fashion-MNIST | directed | 88.09 | 66.63 | 73.17 | 81.76 |
| Fashion-MNIST | undirected | 136.66 | 105.41 | 114.01 | 126.35 |
| Digits | directed | 76.58 | 57.43 | 63.08 | 65.79 |
| Digits | undirected | 109.49 | 84.64 | 88.25 | 100.09 |
| COIL-20 | directed | 52.34 | 28.58 | 37.26 | 44.83 |
| COIL-20 | undirected | 72.15 | 46.35 | 64.57 | 68.20 |

All 30 soft losses fell. Exact ND improved in 14 of 15 directed runs
and 12 of 15 undirected runs. Mean reductions relative to each matched
PCA baseline were 19.0% and 12.3% respectively. All four regressions
were on MNIST. For example, at .05 with undirected edges, exact ND fell
to 104.73 at step 10 and rose to 117.16 by step 100. The penalty for
extra shared neighbors overtook the penalty for lost shared neighbors.
Exact LCMC increased in all 30 runs. These are exploratory comparisons
from a single fixed start per dataset.

All 30 coordinate arrays and both histories at 3,030 states reproduced
on replay. The 30 warm optimization calls took 187.86 s in total on the
local Apple Silicon host, with a median of 10.18 s for 2,000 observations.
Timing excludes preparing original targets, warm-up and exact evaluation.
Peak process RSS including data was 1,260 MiB.

```bash
python -m pytest -q verification/test_nd_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/nd --metric nd
```

## 2026-12-21 · Class-Aware Trustworthiness and Continuity

The two objectives share ordinary T&C ranks, neighborhoods and divisors.
CA-T charges original rank excess on cross-class gains. CA-C charges
projected rank excess on same-class losses. Every candidate enters the
soft top-k threshold and rank comparisons. Labels are fixed per training
run and remain separate from the cached original ranks.

A dense reference uses independently solved thresholds and all pairwise
rank comparisons. Its central differences check both gradients and their
mean. Tests cover original tie intervals, index ties, projected ties,
the four-point perfect-score example with no neighbors retained, changing
labels, singleton classes, geodesic input, CPU and MPS. CUDA was unavailable.

### Matched PCA runs

Use Iris (150), MNIST (2,000), Fashion-MNIST (2,000), Digits (1,797) and
COIL-20 (1,000). Start with the same two-dimensional PCA coordinates as
in the T&C and NH experiments. Use k = 10, CPU float64, 100 Adam updates
and a fixed learning rate of 0.03 times the initial coordinate standard
deviation. The table averages exact CA-T and CA-C with expected ties
and exact NH with index ties equally across datasets. Training and
evaluation share the same labels.

| Objective | Temperature | CA-T | CA-C | NH |
| --- | ---: | ---: | ---: | ---: |
| PCA | | .89459 | .96791 | .58701 |
| Trustworthiness | .02 | .99605 | .95007 | .91930 |
| Trustworthiness | .05 | .99611 | .94661 | .94643 |
| Trustworthiness | .10 | .99542 | .94412 | .95316 |
| Continuity | .02 | .98943 | .99745 | .96018 |
| Continuity | .05 | .99150 | .99703 | .97099 |
| Continuity | .10 | .99397 | .99618 | .97963 |
| Mean | .02 | .99626 | .98130 | .93413 |
| Mean | .05 | .99714 | .98256 | .96277 |
| Mean | .10 | .99708 | .98245 | .96815 |

All 45 training losses fell and the selected exact objective improved in
every run. CA-T alone reduced exact CA-C in all 15 cases. CA-C alone
improved both scores in all 15 cases, as did their mean. The observations
are conditional on one fixed initialization per dataset.

All 45 final coordinate arrays and the selected histories at 4,545 states
reproduced on replay. The 45 warm optimization calls took 76.83 seconds
in total, with a median of 2.93 seconds for 2,000 rows on the local Apple
Silicon host. Timings exclude initial ranking, warm-up and exact evaluation.
Peak process RSS including data was 955 MiB.

```bash
python -m pytest -q verification/test_ca_tnc_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/ca_tnc --metric ca_tnc
```

## 2026-12-21 · Spearman Rank Correlation

The target is the centered, unit-length vector of original average
ranks over unordered pairs. The projected comparison is a linear ramp
clipped at ±1 after dividing each distance difference by temperature
times the global RMS distance. Sorting permits a moving interval to
count saturated terms and sum the remaining differences. The backward
pass accumulates derivatives from both endpoints of each comparison
and differentiates the RMS. The loss is half the squared distance between
the two centered unit vectors, equal to one minus their correlation.

A dense oracle independently compares every pair of distances and uses
SciPy average ranks. Tests check central differences, the cold limit,
coincident rows, rank ties, order permutations, clipping boundaries,
geodesic input and scale invariance. A three-point reversal illustrates
a limitation. All comparisons can saturate at an incorrect ordering,
giving loss 2 and zero gradient. CPU and MPS passed locally. CUDA was
unavailable.

### Matched PCA runs

Start from fixed two-dimensional PCA coordinates. Apply 100 CPU float64
Adam steps at 0.03 times the initial coordinate standard deviation.
Each row reports exact scores averaged equally over Iris (150),
MNIST (2,000), Fashion-MNIST (2,000), Digits (1,797) and COIL-20 (1,000).
T&C uses expected ties and LCMC uses index ties, all at k = 10.

| Training | Spearman | Pearson | T | C | LCMC |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA start | 0.751160 | 0.757828 | 0.871848 | 0.958024 | 0.271190 |
| Spearman 0.02 | 0.889632 | 0.859237 | 0.896446 | 0.951362 | 0.279096 |
| Spearman 0.05 | 0.889633 | 0.859251 | 0.896222 | 0.951369 | 0.278946 |
| Spearman 0.10 | 0.889637 | 0.859328 | 0.896042 | 0.951353 | 0.279117 |
| Pearson | 0.882827 | 0.870057 | 0.902808 | 0.956085 | 0.286539 |

Exact Spearman improved in all 15 runs. The largest within-dataset
spread across temperatures was 0.000050 or less. The largest absolute
difference between final soft and exact Spearman was 0.000114 or less.
Independent SciPy distances and average ranks reproduced the 25 exact
Spearman scores within 1.5e-14. On this Apple Silicon host, optimization
took a median of 10.21 seconds at 2,000 rows (1,999,000 distances),
excluding target construction, warm-up and exact evaluation.

On all four image datasets, trustworthiness improved and continuity
declined at each temperature. To inspect the contributions, center and
unit-normalize the two exact rank vectors u and v. Sum (uᵢ − vᵢ)² / 2
over pairs that are neighbors in either direction in the original
index-tied 10-NN graph. Sum separately over the remaining pairs. The
two terms add to 1 − ρ. For MNIST at 0.05, the first term increased
from 0.000684 to 0.003016 while the second decreased from 0.498063
to 0.170332. These are contributions to global rank error. Continuity
measures rank excess relative to each anchor. One PCA start per
dataset limits generalization.

```bash
python -m pytest -q verification/test_srho_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_srho.py benchmarks/result/stress benchmarks/result/srho
python benchmarks/benchmark_srho.py benchmarks/result/stress benchmarks/result/srho --metric pr
```

## 2026-12-21 · Distance Consistency

The loss averages sigmoid((a − b) / (τs)) over observations. Here a is the
squared distance to the observation's own centroid, b the minimum squared
distance to another centroid and s the mean squared radius about the grand
mean. Centering and rescaling preserve this ratio. Autograd differentiates
the centroids and total scatter, with equal shares for tied rival minima.

Both exact tie policies share a training surrogate. For classes {0, 4}
and {5, 7}, a soft tie at 4 gives a limiting score of 7/8. Strict scoring
gives 3/4, and first-label scoring gives 1 when the first class sorts first.
A separate NumPy calculation loops over rival centroids. Central differences,
PyTorch first and second derivative checks, singleton labels, joint row
permutation and extreme rescaling exercise the training path. CPU and MPS
passed locally. CUDA was unavailable.

### Fixed-label PCA runs

Use the same PCA starts, labels, CPU float64, 100 Adam steps and learning
rate (0.03 times initial coordinate standard deviation) for NH and DSC.
The table reports exact strict DSC, NH with index ties at k = 10, and
within-class retention. For retention, restrict both spaces to each class
before computing index-tied 10-nearest neighbors. Average the overlap
fraction across observations. Average all three measures equally across
Iris (150), MNIST (2,000), Fashion-MNIST (2,000), Digits (1,797) and
COIL-20 (1,000). The temperature units differ between objectives.

| Training | Exact DSC | NH | Within-class retention |
| --- | ---: | ---: | ---: |
| PCA start | 0.580573 | 0.587008 | 0.411230 |
| DSC 0.02 | 0.865980 | 0.864888 | 0.317534 |
| DSC 0.05 | 0.949590 | 0.951909 | 0.287608 |
| DSC 0.10 | 0.987097 | 0.989261 | 0.245878 |
| NH 0.02 | 0.640607 | 0.952374 | 0.281782 |
| NH 0.05 | 0.729342 | 0.974188 | 0.243772 |
| NH 0.10 | 0.802145 | 0.985140 | 0.185646 |

All 15 DSC runs improved exact DSC and NH over PCA. Within-class retention
declined in every run at k = 5, 10 and 20. The largest absolute gap between
soft and strict DSC was 0.035722 on COIL-20 at τ = 0.10. None of the 35
evaluated layouts had an own-centroid tie. For 2,000 observations, the
median time for 100 DSC updates was 0.0645 seconds on the local Apple
Silicon CPU, excluding warm-up and exact evaluation.

On MNIST, 1,843 of 2,000 points had ten same-label neighbors after NH
training at 0.05. Of those, 756 were closer to a rival centroid. After DSC
training at 0.05, 1,555 points had ten same-label neighbors, of which two
were closer to a rival centroid. The results describe one fixed PCA start
per dataset and use the training labels for evaluation.

```bash
python -m pytest -q verification/test_dsc_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/dsc --metric dsc
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/nh --metric nh
```

## 2026-12-21 · Label Trustworthiness and Continuity

Each unordered class pair contributes equally to the two directional
penalties. For DSC, use the same sigmoid margin in both spaces with a
separate mean squared radius for each pair and space. For CH-A, use
the population standard deviation of squared radii and differentiate
the calibrated tanh expression. A change of zero takes zero subgradient.
Each forward pass reuses class centers, residuals and within-class sums.
Only the original training scores are cached across calls for a matching
label partition and temperature.

A NumPy oracle extracts each pair independently, comparing its two
centroids for DSC and using the logistic expression for CH-A. Tests
include central differences, first and second derivatives, exact zero
at identity, the two DSC tie policies, author scaling, singletons,
degenerate pairs, saturation, cache invalidation and extreme units.
CPU and MPS input tests passed locally. CUDA was unavailable.

### Matched initializations

Use Iris (150), MNIST (2,000), Fashion-MNIST (2,000), Digits (1,797)
and COIL-20 (1,000). Start from either PCA or the previous DSC projection
trained at 0.10 from that same PCA. Use 100 Adam updates in CPU float64
at 0.03 times the starting coordinate standard deviation. Optimize
trustworthiness, continuity and their mean separately. DSC uses three
temperatures (0.02, 0.05, 0.10). CH-A takes no temperature.

| Pair score | Runs | Exact objective improved | Unchanged | Decreased |
| --- | ---: | ---: | ---: | ---: |
| DSC | 90 | 65 | 24 | 1 |
| CH-A | 30 | 26 | 4 | 0 |

Changes of at most 1e-10 in magnitude count as unchanged. Of 95 runs
starting below the exact maximum, 91 improved. The remaining four
used the DSC-trained Iris start and optimized continuity or the mean
at 0.02 or 0.05. The sigmoid was saturated, with initial gradient norms
below 1.3e-16 despite positive loss. On Iris from PCA at 0.02, mean
training loss fell from 0.003501 to 0.000831 while the exact mean fell
from 1 to 0.998333. The largest final discrepancy between an individual
soft and strict direction was 0.029505 or less.

### Mean objective

The table averages exact LT and LC under each training configuration's
own class measure, with equal dataset weights. Retention uses the original
10 nearest neighbors recomputed within each class, with index ties, as
in the DSC experiment.

| Start | Pair score | LT before → after | LC before → after | Retention before → after |
| --- | --- | ---: | ---: | ---: |
| PCA | DSC 0.05 | 0.9358 → 0.9919 | 0.9999 → 0.9998 | 0.4112 → 0.3515 |
| PCA | CH-A | 0.9021 → 0.9921 | 0.9797 → 0.9919 | 0.4112 → 0.3698 |
| DSC | DSC 0.05 | 0.9995 → 0.9992 | 0.9655 → 0.9706 | 0.2459 → 0.2453 |
| DSC | CH-A | 1.0000 → 0.9970 | 0.8237 → 0.9221 | 0.2459 → 0.2375 |

Within-class retention declined in all 20 mean-objective runs starting
from PCA. Pooling directed within-class neighbor relations across the
five datasets, 13,985 original relations were present in PCA and missing
after DSC training. Subsequent mean optimization recovered 163 with
DSC at 0.05 and 620 with CH-A. It also lost 347 and 1,576 previously
retained relations, respectively. These observations describe one fixed
PCA start per dataset. The two class measures use different score scales.

Independent evaluation of both directions on the ten initial and 120
final layouts agreed with the exact implementation within 1e-12.
Replaying all 120 runs on this host reproduced every final coordinate
and all 101 states of each history.

```bash
python -m pytest -q verification/test_l_tnc_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_tnc.py benchmarks/result/stress benchmarks/result/dsc --metric dsc
python benchmarks/benchmark_l_tnc.py benchmarks/result/dsc benchmarks/result/l_tnc
```

## 2026-12-21 · Topographic Product

The loss is the square of the global signed Topographic Product. Each
forward pass computes the projected neighbor order anew. On a fixed
ordering branch, rank r has weight

```text
wᵣ = TP / (n k) × sum(1/t for r ≤ t ≤ min(k, n−2)).
```

For anchor i, add wᵣ times the gradient of log distance to the projected
rank-r neighbor and subtract the corresponding term for the original
rank-r neighbor. Both endpoints receive opposite contributions. The
full prefix contains the same IDs in both spaces and has zero derivative.
The final divisor still includes that prefix. Positive distance ties
use the index-selected branch. A change of ordering can cause a jump.

A small direct oracle orders exact squared distances, multiplies rational
ratios and evaluates every prefix separately. Tests check all 23 scoring
fixtures, central differences away from ties, both signs, exact cancellation,
the full-prefix factor, extreme units, geodesic input and repeated updates.
CPU and MPS inputs passed locally. CUDA was unavailable. The NumPy
workspace regression checks the wide float64 distance tile that permits
full-range COIL-20 evaluation without gathering a feature vector for
every neighbor.

### Fixed PCA and random starts

Use Iris (149 distinct rows), MNIST (2,000), Fashion-MNIST (2,000),
Digits (1,797) and COIL-20 (1,000). Iris rows 101 and 142 coincide.
Drop row 142 from both spaces, keeping the previous PCA axes. All
other datasets use the same fixed samples and PCA coordinates as T&C.
The random start uses NumPy default_rng(42) and standard normal 2D
coordinates. Run 100 CPU float64 Adam steps at 0.03 times each start's
coordinate standard deviation. Each row averages five datasets equally.
The overlap column always uses ten neighbors with index ties, including
when training uses every rank. T&C uses expected ties at ten neighbors.

| Start | Training k | Mean absolute TP before → after | Overlap before → after | T after | C after |
| --- | --- | ---: | ---: | ---: | ---: |
| PCA | 5 | 0.4270 → 0.1952 | 0.2894 → 0.3796 | 0.8919 | 0.9573 |
| PCA | 10 | 0.3907 → 0.1951 | 0.2894 → 0.4672 | 0.9135 | 0.9626 |
| PCA | 20 | 0.3493 → 0.1816 | 0.2894 → 0.5266 | 0.9307 | 0.9669 |
| PCA | Full | 0.0631 → 0.0377 | 0.2894 → 0.4739 | 0.9524 | 0.9659 |
| Random | 5 | 0.8970 → 0.6585 | 0.0221 → 0.0254 | 0.5096 | 0.5057 |
| Random | 10 | 0.8182 → 0.6474 | 0.0221 → 0.0300 | 0.5113 | 0.5085 |
| Random | 20 | 0.7381 → 0.6066 | 0.0221 → 0.0362 | 0.5187 | 0.5149 |
| Random | Full | 0.1701 → 0.0892 | 0.0221 → 0.1019 | 0.7046 | 0.6246 |

Absolute TP decreased in all 40 runs. Ten-neighbor overlap increased
in 35 and decreased in five, all on Iris. At k = 10 on Iris, the PCA
run ended at TP −0.007670 with 77.65% overlap. The random run ended
at +0.000023 with 7.38% overlap. Its mean absolute per-anchor contribution
was 0.2464. The 77 positive and 72 negative contributions nearly canceled.
The four-point example X = (0, 1, 3, 4), Y = (0, 3, 8, 1) at k = 1
retained no nearest neighbor at any of the 101 recorded states even as
TP moved from +0.097236 to −0.000387.

Recomputing the signed prefixes by anchor with the same neighbor IDs
agreed with the measured scores at both endpoints within 2.2e-15.
All 40 runs reproduced the saved coordinates and every history entry
on this host.

```bash
python -m pytest -q verification/test_topo_loss.py src/zadu/tests/test_topographic_resources.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_topo.py benchmarks/result/stress benchmarks/result/topo
```

## 2026-12-21 · Gap Index

The fixed objective differentiates through the area shares of the current
Delaunay faces. The soft objective also differentiates through both sets
of inclusion weights. It adapts the inclusion-score idea from
[Rakotosaona et al. (2021)](https://doi.org/10.1145/3478513.3480554)
using normalized empty-circle clearance on current faces and their
single-flip alternatives. See the [GI definition](../docs/measures/gap-index.md)
for the formula and discontinuities. Both modes select the earliest minimum
of the exact GI history. The initial state is eligible.

Use the same five samples and two starts as the Topographic Product
benchmark, including 149 unique Iris rows. For image data the GI benchmark
restores the original bytes and checks that dividing by 255 reproduces the
input. T&C and LCMC retain the baseline units. Each run uses 100 Adam
updates at 0.03 times the initial coordinate standard deviation.
Each row averages the five datasets equally. The last column uses ten
neighbors with index ties at the selected checkpoint.

| Start | Objective | Initial GI | Best GI | Last GI | Initial LCMC | Selected LCMC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PCA | Fixed | 0.6122 | 0.1453 | 0.1494 | 0.2707 | 0.2142 |
| PCA | Soft 0.02 | 0.6122 | 0.1417 | 0.1420 | 0.2707 | 0.1800 |
| PCA | Soft 0.05 | 0.6122 | 0.1085 | 0.1109 | 0.2707 | 0.1941 |
| PCA | Soft 0.10 | 0.6122 | 0.1048 | 0.1083 | 0.2707 | 0.2025 |
| Random | Fixed | 0.7101 | 0.1636 | 0.1655 | 0.0035 | 0.0080 |
| Random | Soft 0.02 | 0.7101 | 0.1850 | 0.1867 | 0.0035 | 0.0052 |
| Random | Soft 0.05 | 0.7101 | 0.1443 | 0.1448 | 0.0035 | 0.0068 |
| Random | Soft 0.10 | 0.7101 | 0.1212 | 0.1214 | 0.0035 | 0.0048 |

All 40 runs reduced exact GI. In 19 runs the selected checkpoint preceded
the final update. Both 0.05 and 0.10 beat fixed training on all ten
matched starts. At 0.02 the count fell to four. These results cover one
random seed and one learning-rate rule. All 20 PCA runs lost LCMC.
On COIL-20 at 0.10, the random start reached lower GI than the PCA start
(0.0949 vs 0.1109), with much lower LCMC (0.0043 vs 0.2137).

All 40 saved embeddings and both histories reproduced exactly on this
host. At selected checkpoints a separate SciPy triangulation with direct
Gram and determinant areas agreed within 4e-15 on these data. Tests also
compare with an independent four-face oracle, finite differences away
from switches, the archived GI cases and a diagonal change at a square.

```bash
python -m pytest -q verification/test_gi_loss.py
python benchmarks/benchmark_stress_optimize.py --output benchmarks/result/stress --download --datasets iris mnist fashion coil20
python benchmarks/benchmark_gi.py benchmarks/result/stress benchmarks/result/gi
```
