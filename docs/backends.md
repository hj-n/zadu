# Execution backends

ZADU uses NumPy/SciPy on the CPU by default. Install an optional backend and
select it explicitly to run supported distance, neighbor, and rank calculations
through MLX or PyTorch. Metric reductions may still run on the CPU.

This page covers evaluation. For [training](guides/training.md),
`loss()` follows the embedding tensor and `optimize()` takes its own
[`device` argument](measures/index.md#training-devices).

## Select a backend

Use `original` and `projection` from the [quickstart](getting-started/quickstart.md).
This example runs with the base installation.

```python
from zadu import ExecutionConfig, ZADU

execution = ExecutionConfig(backend="numpy", device="cpu", dtype="float64")
runner = ZADU([{"id": "tnc", "params": {"k": 10}}], original, execution=execution)
scores = runner.measure(projection)
```

| Backend | Devices | Dtype | Installation |
| --- | --- | --- | --- |
| `numpy` or `auto` | `cpu` | `float64` | Base package |
| `mlx` | `cpu` | `float32`, `float64` | `zadu[mlx]` on Apple Silicon |
| `mlx` | `gpu` | `float32` | `zadu[mlx]` on Apple Silicon |
| `torch` | `cpu`, `cuda` | `float32`, `float64` | `zadu[torch]` |
| `torch` | `mps` | `float32` | `zadu[torch]` on a supported Mac |

To use an accelerator, install its extra, choose a supported configuration
below and pass it as `execution` when constructing the runner.

```python
apple = ExecutionConfig(backend="mlx", device="gpu", dtype="float32")
nvidia = ExecutionConfig(backend="torch", device="cuda", dtype="float64")
```

`backend="auto"` selects NumPy, even when an accelerator is installed. MLX and
PyTorch require an explicit dtype. An explicit unavailable device raises an
error. CUDA uses the shared PyTorch implementation, but the repository's
hardware test jobs cover CPU, MLX, and MPS; no real-CUDA parity result is recorded.

## What runs on the selected device

MLX and PyTorch accelerate specific resources. The following table covers
Euclidean inputs in 0.6.0. A single measure can use both
a device and the CPU.

| Measures | Work on the selected MLX or PyTorch device | CPU work |
| --- | --- | --- |
| `tnc`, `ca_tnc` | Neighbors and selected ranks for `tie_method="index"` | The default `"expected"` uses NumPy for shared priorities. |
| `mrre` | Neighbors and selected ranks | Normalization and score calculation |
| `lcmc`, `nd`, `nh`, `proc`, `snc`, `topo` | Neighbor search | Overlap, graphs, label counts, alignment, sampling and log products |
| `pr`, `stress`, `sn_stress` | Condensed distances when the plan stores pairs | Blocked distance streaming and score reductions |
| `srho`, `nm_stress` | In-memory condensed distances in both spaces | Pair sorting, rank correlation and isotonic fitting. External ordering runs entirely on the CPU. |
| `dtm`, `kl_div` | None | Density, mass and probability calculations |
| `dsc`, `l_tnc`, `ivm`, `c_evm`, `cadi`, `gi` | None | Measure-specific geometry, validation, clustering or sampling |

The `expected_tnc` resource serves both T&C measures. With in-memory
pair ordering, ZADU builds original distances at the selected precision
even when only ordered measures are requested. It can discard those
lengths after sorting if no other measure needs them. Geodesic distances
use the CPU.

## Inspect a run

The top-level `backend` describes the selected provider. Each resource's
`provider` and `details` show where its work ran and any fallback.
Measures without shared resources may have no entry in this list.
Check `last_run_info["runs"]` for individual results from `measure_many()`.

```python
info = runner.last_run_info
print(info["backend"], info["device"], info["dtype"])
for resource in info["resources"]:
    print(resource["kind"], resource["provider"], resource["details"])
print(info["metrics"][0]["effective_params"])
```

For example, the default T&C averages over shared tie priorities exactly. Its `expected_tnc` computation stays on CPU even if you
select a GPU. Switching to `tie_method="index"` changes the scoring rule.
Keep the same rule across devices when comparing performance.

See [CPU computation details](performance/cpu.md) for diagnostic fields
and the [0.6.0 benchmarks](performance/0.6.0-benchmarks.md) for timings
on an Apple M4.

## Precision and performance

For Euclidean neighbors, direct calls and the NumPy provider compare squared
distances of the input coordinates. They refine uncertain comparisons with
integer arithmetic. Exact ties follow each measure’s tie policy. A supplied
distance matrix or spherical distance uses the computed distance values.
The filter applies to neighbor ordering only. It does not change pairwise
distance values used in other formulas.

MLX and PyTorch use their native distance arithmetic and stable index ordering
for equal distances. `float32` can round
distinct distances to the same value, so it can change neighbor membership as
well as the last digits of a score. Use `float64` where available when small
distance differences matter.

The current distance kernels accumulate coordinate differences to avoid
cancellation from subtracting large squared norms. Their timings can differ
from the historical [0.5.1 performance report](performance/0.5.1-acceleration-report.md).
Use the [timing example](performance/index.md) with your measures, data, and
memory budget. Record score differences when comparing backends.

MLX and PyTorch can batch compatible inputs in `measure_many()`. Their
`iter_measure_many()` path is sequential. See
[Evaluate many projections](guides/many-projections.md) for concurrency and
[Memory and execution](guides/execution.md) for budget scope.

To implement another provider, see [Backend extensions](development/backends.md).
