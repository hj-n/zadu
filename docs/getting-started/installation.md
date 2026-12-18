# Installation

ZADU requires Python 3.10 or newer. These docs cover the **0.6.0 candidate**.
The latest PyPI release may have different defaults. If you have an older
installation, see [Migrating from 0.5.4](../guides/migration.md).

## Base package

Install the default NumPy/SciPy execution path from PyPI:

```bash
python -m pip install zadu
```

The base package supports all 22 measures and installs NumPy, SciPy,
scikit-learn, Numba, HDBSCAN, and threadpoolctl. Matplotlib, MLX, and PyTorch
are optional.

## Match these examples

For the development version, run the following from the root of your
candidate checkout. Use the same Python environment for installation and
evaluation.

```bash
python -m pip install -e .
python -c "import zadu, importlib.metadata as m; print(m.version('zadu'), zadu.__file__)"
git rev-parse HEAD
```

Check the module path and commit as well as the version. An editable
checkout can still report the previous release number. For optional
features in this checkout, install extras locally, for example
`python -m pip install -e ".[vis]"`.

Continue to the [quickstart](quickstart.md) for a first evaluation.

## Optional visualization

Install Matplotlib and ZADUVis helpers with:

```bash
python -m pip install "zadu[vis]"
```

See [Visualization](../guides/visualization.md) for an example.

## Optional accelerator backends

Apple Silicon users can install MLX separately:

```bash
python -m pip install "zadu[mlx]"
```

Install PyTorch support with:

```bash
python -m pip install "zadu[torch]"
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

Documentation dependencies are separate:

```bash
python -m pip install -e ".[docs]"
python -m mkdocs serve
```
