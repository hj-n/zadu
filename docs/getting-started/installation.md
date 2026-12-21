# Installation

ZADU 0.6.0 requires Python 3.10 or newer. If you have an older
installation, see [Migrating from 0.5.4](../guides/migration.md).

## Base package

For the evaluation examples, install the base package and check which module Python loads.

```bash
python -m pip install "zadu==0.6.0"
python -c "import zadu; print(zadu.__version__, zadu.__file__)"
```

The base package supports all 22 measures and installs NumPy, SciPy,
scikit-learn, Numba, HDBSCAN, and threadpoolctl. Matplotlib, MLX, and PyTorch
are optional.

Continue to the [quickstart](quickstart.md) for a first evaluation.

## Training with PyTorch

The experimental `loss()` and `optimize()` methods are available in the
0.6.1 development branch. The published 0.6.0 package supports evaluation.
For the [training guide](../guides/training.md), install the source with
the PyTorch extra in a fresh environment.

```bash
git clone --branch codex/differentiable-zadu-0.6.1 https://github.com/hj-n/zadu.git
cd zadu
python -m pip install -e ".[torch]"
python -c "import torch, zadu; print(torch.__version__, zadu.ZADU.optimize)"
```

If you already have this branch checked out, run just the two Python
commands from the repository root. CPU training works without a GPU.
See [training devices](../measures/index.md#training-devices) for MPS and CUDA.

## Optional visualization

Install Matplotlib and ZADUVis helpers with:

```bash
python -m pip install "zadu[vis]==0.6.0"
```

See [Visualization](../guides/visualization.md) for an example.

## Optional accelerator backends

Apple Silicon users can install MLX separately:

```bash
python -m pip install "zadu[mlx]==0.6.0"
```

Install PyTorch support with:

```bash
python -m pip install "zadu[torch]==0.6.0"
```

Installing an accelerator does not select it. Set `backend`, `device`, and
`dtype` in `ExecutionConfig`; see [Execution backends](../backends.md).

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
or install this tested combination in a separate Python 3.10 environment.

```bash
python -m pip install "zadu==0.6.0" "scipy==1.14.1" "numpy==1.26.4"
python -c "import scipy.sparse.linalg, zadu; print(zadu.__version__)"
```

These pins are specific to this workaround.
