# Compare two embeddings

A Swiss roll folds a sheet into three dimensions. Points on adjacent
layers can be close in a straight line and far apart along the sheet.
Which relationships do you want to keep when you draw it in 2D?

![PCA overlaps layers of the Swiss roll while Isomap spreads them across a strip](../assets/swiss-roll.png)

## Fit both projections

Run these blocks in order after [installing ZADU](../getting-started/installation.md).
The example generates all 800 observations locally. Each color in the
figure represents a position along the roll.

```python
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from zadu import ZADU, make_spec

X, position = make_swiss_roll(n_samples=800, random_state=42)
pca = PCA(n_components=2).fit_transform(X)
isomap = Isomap(n_neighbors=10, eigen_solver="dense").fit_transform(X)
```

Isomap uses ten neighbors **to build the embedding**. We will use fifteen
neighbors **to evaluate both embeddings**. These settings serve different
purposes and can be chosen independently.

## Compare scores

[Trustworthiness and Continuity](../measures/trustworthiness-continuity.md)
measure how neighbor sets change. [Scale-Normalized Stress](../measures/scale-normalized-stress.md)
compares all straight-line distances after fitting one positive scale factor.
The reference in both cases is the original 3D space with Euclidean distance.

```python
specs = [make_spec("tnc", k=15), make_spec("sn_stress")]
runner = ZADU(specs, X, return_local=True)
results = runner.measure_many([pca, isomap])

for name, (scores, local) in zip(["PCA", "Isomap"], results):
    tnc, stress = scores
    print(name, round(tnc["trustworthiness"], 3),
          round(tnc["continuity"], 3),
          round(stress["scale_normalized_stress"], 3))
```

| Embedding | Trustworthiness ↑ | Continuity ↑ | Scale-normalized stress ↓ |
| --- | ---: | ---: | ---: |
| PCA | 0.933 | 0.990 | **0.239** |
| Isomap | **0.999** | **0.999** | 0.545 |

For these data, Isomap incurs smaller rank penalties for both gained
and lost neighbors. But unfolding the roll separates nearby layers.
PCA has lower stress, which matters if a reader will compare distances
between points across the whole plot.

## Find the affected observations

The outer list follows the order of the embeddings. Within each result,
the global and local lists follow the order of `specs`. For PCA, find the
five rows with the lowest local trustworthiness.

```python
pca_scores, pca_local = results[0]
trust = pca_local[0]["local_trustworthiness"]
worst = trust.argsort()[:5]
print(worst)
print(pca[worst])
```

These indices identify the same observations in `X`, `pca` and `isomap`.
The second entry, `pca_local[1]`, is `None` because Scale-Normalized Stress
returns one global value. To investigate further, [plot the two local scores](visualization.md).

## Check another neighborhood size

Keep the same projections. Evaluate a few values of `k` to see whether
the ordering depends on the scale of the neighborhoods.

```python
widths = [5, 15, 50]
sweep = ZADU([make_spec("tnc", k=k) for k in widths], X)
by_width = sweep.measure_many([pca, isomap])
for k, left, right in zip(widths, *by_width):
    print(k, left["trustworthiness"], right["trustworthiness"])
```

Keep the results in order. All three requests return the same dictionary
keys, so merging them would lose two neighborhood sizes. For larger sets
of projections, see [batching and streaming](many-projections.md).
