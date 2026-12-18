# Migrating from 0.5.4

The 0.6.0 candidate keeps the 22 short IDs, full measure names and
result keys. Several defaults change what a score means. Record the
checkout revision alongside your specifications. Until a new release is
published, the package version alone cannot identify the implementation.

If you compare projections across versions, score all candidates again
with one set of options. For exact historical reproduction, keep the old
environment, inputs, row order, estimator settings and random seeds.

## Update your code

- Check small datasets before reusing a fixed `k`. For T&C and CA-T&C,
  `k=20` needs at least 22 rows. At `k=n-1`, every other row is a neighbor
  and the maximum possible rank penalty is zero.
- For direct T&C and CA-T&C calls, remove precomputed `knn_ranking_info`
  to use expected ties. If you have rankings that break ties by index,
  pass `tie_method="index"` explicitly.
- Build a new runner after editing `runner.spec_list`. The current runner
  retains its original plan. [Record the effective parameters](reproducibility.md)
  to capture defaults that depend on the dataset size.

## Compare the two tie policies

The two specifications below differ only in the handling of equal
distances. The first uses the development default. The second uses
the 0.5.4 row-index policy.

```python
import numpy as np
from zadu import ZADU, make_spec

original = np.array([[0, 0], [1, 0], [-1, 0], [0, 2]], dtype=float)
projection = original[[0, 2, 3, 1]]
specs = [make_spec("tnc", k=1), make_spec("tnc", k=1, tie_method="index")]
expected, indexed = ZADU(specs, original).measure(projection)
print(expected, indexed)
```

Here both expected scores are 41/48. Both index scores are 1.
Keep results in specification order. Both dictionaries have the same keys,
so merging them would discard one result.

## Choose a scoring convention

| Measure | Development behavior | For comparisons with 0.5.4 |
| --- | --- | --- |
| [`tnc`](../measures/trustworthiness-continuity.md), [`ca_tnc`](../measures/class-aware-trustworthiness-continuity.md) | `tie_method="expected"` averages over row priorities shared by both spaces. Both require `1 <= k <= n-2`. | Set `tie_method="index"`. |
| [`mrre`](../measures/mean-relative-rank-error.md) | `normalization="theoretical"` keeps both scores in [0, 1]. | Set `normalization="paper"`. Scores can be negative. |
| [`nd`](../measures/neighbor-dissimilarity.md) | `graph_mode="directed"` uses outgoing neighbors. | Set `graph_mode="undirected"` for the union with incoming neighbors. |
| [`proc`](../measures/procrustes.md) | Fit the projected positions of the same original neighbors. | Recompute with matched IDs. There is no switch for independently selected patches. |
| [`dsc`](../measures/distance-consistency.md), [`l_tnc`](../measures/label-trustworthiness-and-continuity.md) with DSC | `tie_method="strict"` counts a tied nearest centroid as a failure. | Set `tie_method="first_label"`. Label T&C keeps `dsc_scale="accuracy"`. The author scale is a separate choice. |
| [`snc`](../measures/steadiness-cohesiveness.md) | `mode="theoretical"` uses a theoretical bound and includes zero losses. | Set `mode="legacy"` for the earlier weights and scoring convention. `mode="paper"` uses the observed scale. |
| [`cadi`](../measures/class-angular-distortion-index.md) | `sampling="uniform_triplets"` uses 40 draws per row by default. | Set `sampling="legacy"` for the former sampling order and 10 draws per row. |
| [`gi`](../measures/gap-index.md) | `denominator_floor=0.0`. Projected points must be distinct and span a plane. | `denominator_floor=1e-6` restores the earlier denominator only. |
| [`c_evm`](../measures/clustering-and-external-validation-measure.md) with DBSCAN | `noise_policy="exclude"` drops predicted noise before scoring. K-means remains the default estimator. | Set `noise_policy="as_cluster"` to retain predicted noise as one cluster. |

**Label T&C with CH-A requires a new comparison.** `cvm="ch_btw"` raises
`ValueError`. The new `cvm="ch_a"` selects a different adjusted
Caliński–Harabasz formula. Use 0.5.4 to reproduce CH-btw.

For SnC, record `random_state` and `clustering_strategy`. The name
`"dbscan"` remains an alias for `"hdbscan"` in SnC. The external
validation measure `c_evm` fits DBSCAN when requested. For CADI,
record `random_seed` and the number of draws. Unobserved SnC local
values can be `NaN`. Check the observation mask before aggregating.

## Check coverage before ranking projections

```python
points = np.array([[0], [0], [2], [2], [5]], dtype=float)
labels = np.array([-1, 0, 1, 1, 2])
options = dict(clustering="dbscan", clustering_args={"eps": 0.1, "min_samples": 2})
runner = ZADU([
    make_spec("c_evm", **options),
    make_spec("c_evm", noise_policy="as_cluster", **options),
], points)
excluded, retained = runner.measure(points, label=labels)
coverage = [m["partition"]["retained_fraction"] for m in runner.last_run_info["metrics"]]
assert coverage == [0.8, 1.0]
```

Here `-1` in the supplied labels is an ordinary reference class. The
first score excludes only the last point, which DBSCAN assigned to noise.

## Defaults you can keep

| Measure | What to record |
| --- | --- |
| [`lcmc`](../measures/local-continuity-meta-criteria.md), [`nh`](../measures/neighborhood-hit.md) | Set `k` and preserve row order for index ties. |
| [`ivm`](../measures/internal-validation-measure.md) | The default is Silhouette. Use `p` and `q` only with `measure="davies_bouldin"`. |
| [`dtm`](../measures/distance-to-measure.md) | `method="topoae"` uses `sigma`. The alternative `method="chazal"` requires `mass`. |
| [`kl_div`](../measures/kl-divergence.md) | `method="density"` uses `sigma`. SNE and t-SNE use `perplexity` and different probability spaces. |
| [`pr`](../measures/pearson-r.md), [`srho`](../measures/spearman-rho.md) | Use nonconstant pair distances. Spearman uses average ranks for ties. |
| [`stress`](../measures/stress.md), [`sn_stress`](../measures/scale-normalized-stress.md) | Choose whether the original distance units matter. Only the second fits a global scale. |
| [`nm_stress`](../measures/non-metric-stress.md) | `ties="secondary"` fits equal lengths to tied original distances. `"primary"` allows distinct fitted lengths. |
| [`topo`](../measures/topographic-product.md) | `k=20` needs at least 21 rows. `k=None` selects all ranks and requires quadratic neighbor storage. |

For a reproducible baseline, use NumPy float64. Record the
[backend and dtype](../backends.md) and the [memory and disk settings](execution.md)
if you change them. Review the [verification table](../correctness/index.md)
for the scope of each numerical check.
