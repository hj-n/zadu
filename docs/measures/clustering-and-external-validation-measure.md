# Clustering and External Validation

Cluster a projection, then compare the fitted partition with the supplied labels.
The class names and the cluster IDs may use completely different numbering.

Read the result under `{clustering}_{measure}`, for example `kmeans_arand`. All four measures have a target of 1. Adjusted scores can be negative. NMI and V-measure range from 0 to 1. Use at least two reference classes.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "c_evm", "params": {"clustering": "kmeans", "measure": "arand"}}]
runner = ZADU(specs, original)
scores = runner.measure(projection, label=labels)[0]
partition = runner.last_run_info["metrics"][0]["partition"]
```

### DBSCAN noise and coverage

**In the development version, DBSCAN excludes predicted noise by default.**
DBSCAN fits all projection rows once. ZADU then applies `noise_policy`
to the fitted labels.

- `"exclude"` removes rows where DBSCAN predicted `-1`. A reference label
  of `-1` is a regular class. All counts and expectations use the retained
  rows. If no rows or fewer than two reference classes remain, scoring
  raises `ValueError`.
- `"as_cluster"` retains every row and treats all fitted noise as one
  group, reproducing the 0.5.4 scoring policy.

[Ester et al. (1996), Definition 6](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf#page=3)
place noise outside the discovered clusters. ZADU chooses exclusion
for external scoring. Both policies use the same fitted partition.

```python
from zadu.measures import clustering_and_external_validation_measure as evm

points = [[0], [0], [2], [2], [5]]
truth = [-1, 0, 1, 1, 2]
result, info = evm.measure(
    points, truth, clustering="dbscan",
    clustering_args={"eps": 0.1, "min_samples": 2},
    return_info=True,
)
assert result["dbscan_arand"] == 4 / 7
assert info["retained_fraction"] == 4 / 5
```

Report coverage alongside the score. Perfect agreement on a small
retained subset says little about the excluded rows. The direct function
returns only the score dictionary unless `return_info=True`. The runner
records the same fields under `last_run_info["metrics"][i]["partition"]`.
For `measure_many` inspect the corresponding entry in `last_run_info["runs"]`.

| Field | Meaning |
| --- | --- |
| `total_rows` | Rows supplied to the estimator |
| `noise_count` | Fitted noise rows, including those retained by `as_cluster` |
| `retained_rows` | Rows used for scoring |
| `retained_fraction` | Retained rows divided by total rows |
| `retained_classes` | Distinct reference labels used for scoring |
| `fit_reused` | An earlier request on this projection supplied the fitted labels |

## Definition

### Fitting the partition

`clustering="kmeans"` defaults to the number of distinct reference labels,
`random_state=0` and `n_init="auto"`. Override estimator options with
`clustering_args`. For `clustering="dbscan"`, set `eps` in projection
units and choose `min_samples`. Euclidean DBSCAN uses a KD-tree for
`algorithm="auto"` and direct squared differences for `"brute"` to
preserve small separations after translation.

Requests with matching estimator settings using simple Python scalar
arguments share one fit per projection, even across noise policies and
scores. Arrays, callbacks and mutable random generators bypass reuse.
Pass score options outside `clustering_args`. Only DBSCAN accepts
`noise_policy`.

### Pair agreement

The default `measure="arand"` computes adjusted Rand. Let P and Q count
unordered pairs grouped together in the reference and fitted partitions.
Let A count pairs grouped together in both and E = PQ / (n(n − 1)/2).
The adjusted score is (A − E) / ((P + Q)/2 − E) for a positive denominator.

### Information scores

For contingency counts nᵢⱼ with margins aᵢ and bⱼ, mutual information I sums
(nᵢⱼ/n) log(n nᵢⱼ / (aᵢ bⱼ)) over nonempty cells. Let X and Y be the reference
and fitted entropies. For AMI and NMI, `average_method` selects their mean
M. Choose `"arithmetic"` (default), `"geometric"`, `"min"` or `"max"`.

- `nmi` returns I/M. With `"min"` a refinement can also score 1.
- `ami` returns (I − E[I]) / (M − E[I]) with fixed margins. The implementation
  computes conditional entropies and their hypergeometric expectations
  to retain precision when most groups are singletons.
- `vmeasure` returns (1 + β) I / (X + βY). Only this score accepts `beta`,
  a finite positive weight. Increasing it gives completeness more weight.
  The default 1 gives arithmetic NMI.

Equivalent partitions score 1, including two all-singleton partitions.
A single fitted group is valid and gives zero under the default options.
If a nondefault mean makes a denominator zero for unequal partitions,
the request raises `ValueError`. This can occur for `"min"` AMI when
one partition consists entirely of singletons.

## Verification

The independent reference uses prescribed partitions and small fixed-margin
permutations. Checks cover all eight keys, both noise policies, a reference
class named `-1`, four entropy averages and weighted V-measure.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/c_evm.json` for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1c94c945acc0f3225e02876b9b42c9d37b0c0ba7/src/zadu/measures/clustering_and_external_validation_measure.py)
and [score calculations](https://github.com/hj-n/zadu/blob/1c94c945acc0f3225e02876b9b42c9d37b0c0ba7/src/zadu/measures/utils/external_scores.py)

## References

- [Lawrence Hubert, Phipps Arabie (1985). Comparing partitions](https://doi.org/10.1007/BF01908075). Section 2.1, equations (2)–(5).
- [Nguyen Xuan Vinh, Julien Epps, James Bailey (2009). Information theoretic measures for clusterings comparison: is a correction for chance necessary?](https://doi.org/10.1145/1553374.1553511). Equation (27), arithmetic AMI.
- [Nguyen Xuan Vinh, Julien Epps, James Bailey (2010). Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance](https://www.jmlr.org/papers/v11/vinh10a.html). Table 2 and section 4.1.
- [Andrew Rosenberg, Julia Hirschberg (2007). V-Measure: A Conditional Entropy-Based External Cluster Evaluation Measure](https://aclanthology.org/D07-1043/). Section 2, pp. 411–412.
