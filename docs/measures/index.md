# Measure reference

[Choose by question, labels and pointwise support](../guides/choosing-measures.md)
or [run a first example](../getting-started/quickstart.md).

ZADU exposes 22 measures. Short aliases and full module IDs are accepted by
`ZADU`; the tables below use the short aliases intended for specifications.
Ranges describe ZADU's outputs. “Best” gives the target value for the
property being measured, not a guarantee that the whole projection is faithful.
`n` is the sample count. Parameters and input restrictions follow the tables.

`nh`, `dsc`, `ivm`, and `c_evm` evaluate a projection against class labels.
`ca_tnc`, `l_tnc`, and `cadi` compare class-related structure between spaces.
All seven require a label for each row.

Open a measure name for its definition, parameters and sources. The
[verification table](../correctness/index.md#measures) summarizes the checks.

## Local measures

| Measure and paper | ID | Return keys | Range; best |
| --- | --- | --- | --- |
| [Trustworthiness and Continuity](trustworthiness-continuity.md)<br>[Venna & Kaski (2001)](https://doi.org/10.1007/3-540-44668-0_68) | `tnc` | `trustworthiness`, `continuity` | [0, 1]; 1 |
| [Mean Relative Rank Error](mean-relative-rank-error.md)<br>[Lee & Verleysen (2009)](https://doi.org/10.1016/j.neucom.2008.12.017) | `mrre` | `mrre_false`, `mrre_missing` | [0, 1] by default, ≤ 1 with `paper`; 1 |
| [Local Continuity Meta-Criteria](local-continuity-meta-criteria.md)<br>[Chen & Buja (2009)](https://doi.org/10.1198/jasa.2009.0111) | `lcmc` | `lcmc` | [max(0, 2k−m)/k − k/m, 1 − k/m] with m = n−1; 1 − k/m |
| [Neighborhood Hit](neighborhood-hit.md)<br>[Paulovich et al. (2008)](https://doi.org/10.1109/TVCG.2007.70443) | `nh` | `neighborhood_hit` | [0, 1]; 1 |
| [Neighbor Dissimilarity](neighbor-dissimilarity.md)<br>[Fujiwara et al. (2023)](https://doi.org/10.1109/PacificVis56936.2023.00021) | `nd` | `neighbor_dissimilarity` | [Depends on n and k](neighbor-dissimilarity.md#range-and-sample-size), ≥ 0; 0 |
| [Class-Aware Trustworthiness and Continuity](class-aware-trustworthiness-continuity.md)<br>[Colange et al. (2020)](https://proceedings.neurips.cc/paper/2020/hash/99607461cdb9c26e2bd5f31b12dcf27a-Abstract.html) | `ca_tnc` | `ca_trustworthiness`, `ca_continuity` | [0, 1]; 1 |
| [Procrustes](procrustes.md)<br>[Goldberg & Ritov (2009)](https://doi.org/10.1007/s10994-009-5107-9) | `proc` | `procrustes` | non-negative; 0 |

## Cluster-level measures

| Measure and paper | ID | Return keys | Range; best |
| --- | --- | --- | --- |
| [Steadiness and Cohesiveness](steadiness-cohesiveness.md)<br>[Jeon et al. (2021)](https://doi.org/10.1109/TVCG.2021.3114833) | `snc` | `steadiness`, `cohesiveness` | sampled scores, target 1 |
| [Distance Consistency](distance-consistency.md)<br>[Sips et al. (2009)](https://doi.org/10.1111/j.1467-8659.2009.01467.x) | `dsc` | `distance_consistency` | [0, 1]; 1 |
| [Internal Validation Measure](internal-validation-measure.md)<br>[Silhouette](https://doi.org/10.1016/0377-0427%2887%2990125-7), [Calinski-Harabasz](https://doi.org/10.1080/03610927408827101), [Davies-Bouldin](https://doi.org/10.1109/TPAMI.1979.4766909) | `ivm` | selected measure name | depends on selection; depends on selection |
| [Clustering and External Validation](clustering-and-external-validation-measure.md)<br>[Adjusted Rand](https://doi.org/10.1007/BF01908075), [AMI/NMI](https://www.jmlr.org/papers/v11/vinh10a.html), [V-measure](https://aclanthology.org/D07-1043/) | `c_evm` | `{clustering}_{measure}` | depends on selection; depends on selection |
| [Label Trustworthiness and Continuity](label-trustworthiness-and-continuity.md)<br>[Jeon et al. (2024)](https://doi.org/10.1109/TVCG.2023.3327187) | `l_tnc` | `label_trustworthiness`, `label_continuity` | [0, 1] by default, [−1, 1] on the author scale |
| [Class Angular Distortion Index](class-angular-distortion-index.md)<br>[Gunaratne et al. (2026)](https://doi.org/10.1111/cgf.70465) | `cadi` | `class_angular_distortion_index` | [0, 1] by default, [0, 4] on the paper scale. Best is 0 |

## Global measures

| Measure and paper | ID | Return keys | Range; best |
| --- | --- | --- | --- |
| [Normalized Stress](stress.md)<br>[Smelser et al. (2024)](https://doi.org/10.1109/BELIV64461.2024.00010) | `stress` | `stress` | [0, ∞), best 0 |
| [Non-Metric Stress](non-metric-stress.md)<br>[Kruskal (1964)](https://doi.org/10.1007/BF02289565) | `nm_stress` | `non_metric_stress` | [0, √(1 − 2/n)] for secondary ties, best 0 |
| [Scale-Normalized Stress](scale-normalized-stress.md)<br>[Smelser et al. (2024)](https://doi.org/10.1109/BELIV64461.2024.00010) | `sn_stress` | `scale_normalized_stress` | [0, √(1 − 1/(n − 1)²)], best 0 |
| [Kullback–Leibler Divergence](kl-divergence.md)<br>[Moor et al. (2020)](https://proceedings.mlr.press/v119/moor20a.html) | `kl_div` | `kl_divergence` | Nonnegative, best 0 for density, SNE and t-SNE |
| [Distance-to-Measure](distance-to-measure.md)<br>[Moor et al. (2020)](https://proceedings.mlr.press/v119/moor20a.html), [Chazal et al. (2011)](https://doi.org/10.1007/s10208-011-9098-0) | `dtm` | `distance_to_measure` | [0, 2) for TopoAE, [0, √(1 − 1/(nm))] for Chazal. Best is 0 |
| [Topographic Product](topographic-product.md)<br>[Bauer & Pawelzik (1992)](https://doi.org/10.1109/72.143371) | `topo` | `topographic_product` | real-valued; 0 |
| [Pearson Correlation](pearson-r.md)<br>[Pearson (1896)](https://doi.org/10.1098/rsta.1896.0007), [Heiser & Lau (2020)](https://doi.org/10.1016/j.celrep.2020.107576) | `pr` | `pearson_r` | [−1, 1], best 1 |
| [Spearman Rank Correlation](spearman-rho.md)<br>[Spearman (1904)](https://doi.org/10.2307/1412159), [Espadoto et al. (2021)](https://doi.org/10.1109/TVCG.2019.2944182) | `srho` | `spearman_rho` | [−1, 1], best 1 |

Pearson and Spearman use each unordered pair of distinct rows once. Equal
distances remain in the vectors. Both vectors must have nonzero variance.
Both require at least three rows and have no score parameters.
Spearman uses average ranks for equal computed distances.

## Gap-based regional measure

| Measure and paper | ID | Return keys | Range; best |
| --- | --- | --- | --- |
| [Gap Index](gap-index.md)[^gap]<br>[Ros et al. (2026)](https://arxiv.org/abs/2607.28324) | `gi` | `gap_index` | [0, 1); 0 |

Gap Index measures distortion in empty triangular regions of a two-dimensional
projection. See the [dedicated guide](gap-index.md) for regional output.

[^gap]: Introduced by Jaume Ros, Alessio Arleo, and Fernando Paulovich. ZADU's
    adaptation retains the upstream MIT license and pinned provenance; see the
    [third-party notice](https://github.com/hj-n/zadu/blob/master/THIRD_PARTY_NOTICES.md).

## Experimental training API

[Install the training version with PyTorch](../getting-started/installation.md#training-with-pytorch)
and use one specification per runner. See the [training guide](../guides/training.md)
for coordinate optimization and a PyTorch encoder.
The 20 measures below support training. Steadiness and Cohesiveness
(`snc`) and Clustering and External Validation (`c_evm`) support evaluation
only. Full-batch training cannot enforce a memory budget.

- `runner.loss(y, ...)` returns a scalar on the input tensor's device
  in its dtype (float32 or float64). Pass the entire embedding.
- `runner.optimize(init=..., ...)` returns a NumPy array. With
  `return_history=True`, it returns `(embedding, history)`. Each list
  starts at step 0 and contains `steps + 1` entries. The default is
  200 Adam updates at `lr=0.1` in coordinate units.
- Use the same `label`, `objective` and `temperature` arguments with
  both calls. A required label supplies one class per observation.
  Omit unused arguments. Configure measure parameters such as `k` or
  `method` in the specification.
- `history["loss"]` tracks the minimized objective. Keys beginning
  with `soft_` describe the training approximation. Call `measure()`
  to evaluate the returned embedding.

| Alias | Label required | Objective choices, default first | Temperature | History keys besides `loss` |
| --- | --- | --- | --- | --- |
| `stress` | No | — | — | `stress` |
| `sn_stress` | No | — | — | `scale_normalized_stress` |
| `nm_stress` | No | — | — | `non_metric_stress` |
| `pr` | No | — | — | `pearson_r` |
| `srho` | No | — | 0.05 | `soft_spearman_rho` |
| `kl_div` | No | — | — | `kl_divergence` |
| `dtm` | No | — | — | `distance_to_measure` |
| `proc` | No | — | — | `procrustes` |
| `topo` | No | — | — | `topographic_product` |
| `tnc` | No | `mean`, `trustworthiness`, `continuity` | 0.05 | `soft_trustworthiness`, `soft_continuity` |
| `ca_tnc` | Yes | `mean`, `trustworthiness`, `continuity` | 0.05 | `soft_ca_trustworthiness`, `soft_ca_continuity` |
| `mrre` | No | `mean`, `false`, `missing` | 0.05 | `soft_mrre_false`, `soft_mrre_missing` |
| `lcmc` | No | — | 0.05 | `soft_lcmc` |
| `nh` | Yes | — | 0.05 | `soft_neighborhood_hit` |
| `nd` | No | — | 0.05 | `soft_neighbor_dissimilarity` |
| `ivm` | Yes | — | — | Selected `measure` key, one of `silhouette`, `calinski_harabasz`, `davies_bouldin` |
| `dsc` | Yes | — | 0.05 | `soft_distance_consistency` |
| `cadi` | Yes | — | — | `class_angular_distortion_index` |
| `l_tnc` | Yes | `mean`, `trustworthiness`, `continuity` | 0.05 for DSC only | `soft_label_trustworthiness`, `soft_label_continuity` for DSC. CH-A drops `soft_` |
| `gi` | No | `fixed`, `soft` | 0.05 for `soft` only | `gap_index` |

For `tnc`, `ca_tnc` and `mrre`, a single direction records only its
own score. Label T&C always records both. Temperatures must be positive
and finite. Their units depend on the measure.

The returned coordinates are the last iterate except for `gi`, which
returns the earliest minimum of the exact `gap_index` history. CADI
samples once per optimization. Use an integer `random_seed` in its
specification for repeatable comparisons with separate loss calls.
For t-SNE KL, `scale="optimal"` is evaluation only.

### Training devices

`optimize()` defaults to CPU float64. On supported Macs, `device="mps"`
uses two-dimensional float32 coordinates. Use CPU optimization for
density KL, SNE KL, Chazal DTM, CH and Davies–Bouldin. Their `loss()`
methods still accept MPS tensors. For CUDA training use `loss()` with
a PyTorch optimizer.

An MPS tensor can involve CPU work. For `srho`, `topo`, `l_tnc` and
`gi`, the CPU computes the objective and gradient while MPS runs Adam.
Non-metric Stress fits its monotone regression on CPU. Other objectives
can use CPU fallback calculations depending on input size, numerical
checks and Metal availability.

## Parameters and input restrictions

### Neighborhood size

`tnc`, `mrre`, `lcmc`, `nh`, `ca_tnc`, `nd`, `topo`, and `proc` default to
`k=20`. Use an integer with `1 <= k < n`. T&C and class-aware T&C require
`k <= n - 2` (22 samples for the default).
Local Procrustes requires `2 <= k < n`. It uses `tie_method="index"` and
selects rows once in the original space for both patches.
For Topographic Product, the default requires at least 21 rows.
Passing `k=None` selects all `n-1` neighbors. The sign can change
with the cutoff. Equal positive distances use `ties="index"`.
For Steadiness and Cohesiveness, omission and `k=None` both select
`floor(sqrt(n))`. Require `2 <= k < n`.

ZADU returns MRRE as **one minus normalized rank error**, so larger values are
better. The default `normalization="theoretical"` uses the largest
attainable error. Use `normalization="paper"` for the 0.5.4 divisor, which
allows negative scores. MRRE always breaks ties by row index.

ND now defaults to `graph_mode="directed"`. Use `graph_mode="undirected"`
for the 0.5.4 graph convention. Both modes use binary edges and
`tie_method="index"`.

NH uses `tie_method="index"` and counts matching labels among the first
`k` projected neighbors. One class gives 1 and all unique labels give 0.

LCMC uses `tie_method="index"` and has upper bound `1 - k / (n - 1)`.
Negative values mean fewer shared neighbors than expected by chance.
At `k=n-1` every LCMC score is zero. Topographic Product is signed.
[Zero can hide complete neighbor loss](topographic-product.md#can-zero-hide-complete-neighbor-loss).

### Density bandwidth

TopoAE `dtm` and density `kl_div` use `sigma=0.1`, which must be positive. Each space's distances
are divided by their maximum before applying the kernel
`exp(-(distance / maximum_distance)**2 / sigma)`. Choose `sigma` for the
density scale you want to compare, and keep it fixed across projections.

For `dtm` with `method="chazal"`, omit `sigma` and supply `mass` between
1/n and 1, excluding both endpoints.

### Neighbor probabilities

For [KL divergence](kl-divergence.md#sne-and-t-sne) with `method="sne"`
or `method="tsne"`, use `perplexity` (default 30) and omit `sigma`.
Only t-SNE accepts `scale`. Choose `"none"` for the supplied coordinates
or `"optimal"` to search across scales.

### Steadiness and Cohesiveness

| Parameter | Default | Meaning |
| --- | --- | --- |
| `iteration` | `150` | Walks per direction |
| `walk_num_ratio` | `0.3` | Walk count relative to the number of samples |
| `alpha` | `0.1` | Positive offset in the similarity-to-distance conversion `1 / (similarity + alpha)` |
| `k` | `None` | Uses `floor(sqrt(n))`; pass an integer to override |
| `mode` | `"theoretical"` | [Scale and comparison rules](steadiness-cohesiveness.md#definition). Also accepts `"paper"` and `"legacy"` |
| `tie_method` | `"index"` | Break distance ties by row index |
| `clustering_strategy` | `"hdbscan"` | `"dbscan"` aliases HDBSCAN here. Also accepts `"kmeans"` and `"N-means"` for a positive integer N |
| `random_state` | `None` | Seed or NumPy generator |
| `n_jobs` | `1` | Iteration workers; collection execution may reduce this to avoid nested ZADU workers |

### CADI

[CADI](class-angular-distortion-index.md#sampling) requires two rows from one
class and an anchor from another. `sampling="uniform_triplets"` draws `40 * n`
eligible triples by default. `sampling="legacy"` keeps the 0.5.4 conventions
and defaults to `10 * n` draws. Set a positive `n_triplets` to override the
count or an integer `random_seed` to repeat draws. For `sampling="exact"`
leave both at their defaults of `0` and `None`. Use `scale="paper"` to
multiply the default unit result by four in uniform or exact mode.

### Gap Index

The 2D projection must have distinct rows and span a plane. Both spaces
need positive total triangle area. The defaults are
`metric="euclidean"` for the original space and `denominator_floor=0.0`
for signed deformations. Use `1e-6` for the 0.5.4 denominator. See the
[Gap Index guide](gap-index.md) for other distance functions, precomputed
distances, and regional output.

### Degenerate inputs

T&C and class-aware T&C accept duplicates. Both average over shared tie
priorities by default
(`tie_method="expected"`). Use `tie_method="index"` for row ID priority.
Other measures have their own restrictions. Pearson and Spearman require nonconstant distance values.
Normalized Stress requires at least one positive original distance. A collapsed
projection scores 1. The score has no tuning parameters. Scale-Normalized
and Non-Metric Stress require at least one positive distance in each space.
Scale-Normalized Stress fits one positive multiplier for all projected
distances and needs a pair with positive length in both spaces.
The Stress bounds use n for the number of observations and allow coincident rows.
Density measures require nonzero distances in both spaces.
Procrustes requires positive variance in every original neighborhood and
a projection dimension no greater than the original dimension.
Topographic Product requires
positive distances in its ratios. IVM requires between 2 and `n - 1` classes.

## String-valued options

### Non-Metric Stress

For `nm_stress`, `ties="secondary"` (default) assigns one fitted length
to all pairs at the same original distance. Use `ties="primary"` to
allow different fitted lengths within ties. See the [worked example](non-metric-stress.md#how-ties-affect-the-score).

### Internal validation

`ivm` accepts `silhouette`, `calinski_harabasz`, or `davies_bouldin` as its
`measure`. Silhouette ranges from −1 to 1 (higher is better),
Calinski–Harabasz is non-negative (higher is better), and Davies–Bouldin is
non-negative (lower is better). Label `-1` counts as a class. CH requires
positive within-class scatter. Only Davies–Bouldin accepts `p` (centroid
norm, default 2, at least 1) and `q` (radius power mean, default 1,
positive). Require finite exponents and distinct centroids.

### Clustering and external validation

`c_evm` accepts:

- `measure`: `arand`, `ami`, `nmi`, or `vmeasure`
- `clustering`: `kmeans` or `dbscan`

With `clustering="kmeans"`, `n_clusters` defaults to the number of unique
labels and `random_state` defaults to `0`. Override them through
`clustering_args`. All four validation scores are higher-is-better, with 1
indicating agreement. Adjusted Rand and adjusted mutual information may be
negative; normalized mutual information and V-measure range from 0 to 1.
DBSCAN excludes predicted noise by default. Use `noise_policy="as_cluster"`
to retain those rows as a group. Check the evaluated fraction and keep
at least two reference classes. AMI and NMI accept `average_method`
(`arithmetic`, `geometric`, `min` or `max`). V-measure accepts finite
`beta > 0` with default 1. See the [score definitions](clustering-and-external-validation-measure.md).

### Distance Consistency

`dsc` requires at least two classes and accepts singleton classes.
The default `tie_method="strict"` counts a tie for nearest as a failure.
With `tie_method="first_label"` the first tied class in sorted label
order wins. Both modes include each point in its own class mean.

### Label trustworthiness and continuity

`l_tnc` defaults to `cvm="dsc"`, `tie_method="strict"` and
`dsc_scale="accuracy"`. Choose `tie_method="first_label"` for sorted-label
ties. `dsc_scale="author"` selects that tie policy and permits negative scores.

The [CH-A option](label-trustworthiness-and-continuity.md#moving-from-ch-btw-to-ch-a)
uses `cvm="ch_a"` alone. It replaces the 0.5.4 `ch_btw` formula.

Invalid option strings raise `ValueError` with the allowed values.

## Pointwise return keys

With `return_local=True`, the runner returns `(global_scores, local_scores)`.
Both lists follow specification order; unsupported local entries are `None`.
The local dictionaries use the keys below. Each value is an array of length `n`.

| ID | Local return keys |
| --- | --- |
| `tnc` | `local_trustworthiness`, `local_continuity` |
| `mrre` | `local_mrre_false`, `local_mrre_missing` |
| `lcmc` | `local_lcmc` |
| `nh` | `local_neighborhood_hit` |
| `ca_tnc` | `local_ca_trustworthiness`, `local_ca_continuity` |
| `snc` | `local_steadiness`, `local_cohesiveness` |

For the history of the original 17 measures, see Table 1 of the
[ZADU paper](https://doi.org/10.1109/VIS54172.2023.00048).
