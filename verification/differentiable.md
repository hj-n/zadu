# Differentiable ZADU development log

## 2026-12-20 · Normalized Stress

The approved objective is squared Normalized Stress (option B). The
experimental `ZADU.loss(y)` accepts one `stress` specification. The 0.6.0
`measure()` score remains unsquared. Starting point is v0.6.0 (f1fce02).

Only original distances, their norm, and unordered pair indices persist.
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
