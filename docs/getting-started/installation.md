# Installation

ZADU 0.6.1 requires Python 3.10 or newer. If you have an older
installation, see [Migrating from 0.5.4](../guides/migration.md).

## Base package

For the evaluation examples, install the base package and check which module Python loads.

```bash
python -m pip install "zadu==0.6.1"
python -c "import zadu; print(zadu.__version__, zadu.__file__)"
```

The base package supports all 22 measures and installs NumPy, SciPy,
scikit-learn, Numba, HDBSCAN, and threadpoolctl. Matplotlib, MLX, and PyTorch
are optional.

Continue to the [quickstart](quickstart.md) for a first evaluation.

## Training with PyTorch

For the [training guide](../guides/training.md), install the PyTorch
extra. The experimental `loss()` and `optimize()` methods are new in 0.6.1.

```bash
python -m pip install "zadu[torch]==0.6.1"
python -c "import torch, zadu; print(zadu.__version__, torch.__version__)"
```

CPU training works without a GPU. See
[training devices](../measures/index.md#training-devices) for MPS and CUDA.
From a source checkout, use `python -m pip install -e ".[torch]"`.

## Optional visualization

Install Matplotlib and ZADUVis helpers with:

```bash
python -m pip install "zadu[vis]==0.6.1"
```

See [Visualization](../guides/visualization.md) for an example.

## Optional accelerator backends

Apple Silicon users can install MLX separately:

```bash
python -m pip install "zadu[mlx]==0.6.1"
```

The [PyTorch extra](#training-with-pytorch) also enables the PyTorch
evaluation backend. To select a backend for evaluation, set `backend`,
`device`, and `dtype` in `ExecutionConfig`. See [execution backends](../backends.md).

## Development installation

Clone the repository and install an editable development environment:

```bash
git clone https://github.com/hj-n/zadu.git
cd zadu
python -m pip install -e ".[dev]"
```

For a source checkout, also record the revision with `git rev-parse HEAD`.
To add optional features locally, install the matching extra, for example
`python -m pip install -e ".[vis]"`.

Documentation dependencies are separate.

```bash
python -m pip install -e ".[docs]"
python -m mkdocs serve
```

## SciPy import error on Apple Silicon with Python 3.10

On macOS 27.0.1 with Python 3.10, we observed an `_spropack` loading
error with SciPy 1.15.3. To check for this issue, run
`python -c "import scipy.sparse.linalg"`. If it fails with an error
mentioning `__thread_bss`, use a fresh Python 3.11 or newer environment
or pin SciPy and NumPy in a separate Python 3.10 environment.

```bash
python -m pip install "zadu==0.6.1" "scipy==1.14.1" "numpy==1.26.4"
python -c "import scipy.sparse.linalg, zadu; print(zadu.__version__)"
```

These pins are specific to this workaround.
