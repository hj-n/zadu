# Reproduce an evaluation

Two runs can share a measure ID and use different scoring rules. Keep the
inputs, row order and evaluation settings with the scores. When comparing
versions, start with the [migration guide](migration.md).

## Record one run

This example uses the Iris dataset bundled with scikit-learn. It records
the arguments supplied by the user alongside the settings ZADU resolved
for the data. The example uses integer seeds so the specifications can be
saved as JSON.

```python
import json
from importlib.metadata import version

from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from zadu import ZADU, make_spec

X, labels = load_iris(return_X_y=True)
Y = PCA(n_components=2, svd_solver="full").fit_transform(X)
runner = ZADU([
    make_spec("tnc", k=10, tie_method="expected"),
    make_spec("cadi", random_seed=42),
], X)
scores = runner.measure(Y, label=labels)
info = runner.last_run_info
record = {
    "versions": {p: version(p) for p in ("zadu", "numpy", "scipy", "scikit-learn")},
    "data": "sklearn.datasets.load_iris, original order, no scaling",
    "embedding": "PCA(n_components=2, svd_solver='full')",
    "specs": runner.spec_list,
    "effective": [m["effective_params"] for m in info["metrics"]],
    "execution": {k: info[k] for k in ("backend", "device", "dtype")},
    "scores": scores,
}
print(json.dumps(record, indent=2, allow_nan=False))
```

The two parameter lists answer different questions.

- `specs` preserves explicit choices and leaves omitted arguments out.
  Pass it to a new runner to apply the same policy to another dataset.
- `effective` shows the values used for this run. For 150 rows, the
  default CADI sampler draws 6,000 triplets. A new runner with 100 rows
  would draw 4,000. Specify `n_triplets` to fix the count across datasets.

## Replay the same inputs

```python
replay = ZADU(record["specs"], X)
repeated_scores = replay.measure(Y, label=labels)
```

This example uses the default NumPy backend. For other environments,
also recreate the [execution settings](../reference/configuration.md).
Run diagnostics describe arrays, generators and callables by type.
Save those inputs separately if you use them.

## Before publishing

- Save an immutable dataset reference or checksum, row IDs, preprocessing,
  labels and embedding coordinates. Record the algorithm and seed used to
  fit each projection.
- Record the Git commit for a source checkout. During development, several
  commits can report the same package version.
- Set `random_state` for SnC and `random_seed` for sampled CADI. Report
  sampling settings and inspect [SnC coverage](../measures/steadiness-cohesiveness.md#pointwise-scores).
  Strict JSON rejects `NaN`. If a score is undefined, record its reason
  and use an explicit missing value in the exported data.
- For device comparisons, record [which resources ran where](../backends.md#inspect-a-run).
  Include memory and disk budgets, workers and hardware when reporting time.
- Cite the [ZADU paper and software version](../index.md#citation)
  along with the sources linked from each [measure guide](../measures/index.md).
