# Clustering and External Validation

Cluster a projection, then compare the fitted partition with the supplied labels.
The class names and the cluster IDs may use completely different numbering.

Read the result under `{clustering}_{measure}`, for example `kmeans_arand`. All four measures have a target of 1. Adjusted scores can be negative. NMI and V-measure range from 0 to 1. Use at least two reference classes.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "c_evm", "params": {"clustering": "kmeans", "measure": "arand"}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Supply one label per row. The score uses only the projection and labels. The runner also takes the original array.

## Definition

### Fitting the partition

`clustering="kmeans"` uses the number of distinct reference labels as the default cluster count, `random_state=0` and `n_init="auto"`. Override estimator options with `clustering_args`. For `clustering="dbscan"`, set `eps` in projection units and choose `min_samples`. The fitted noise label participates as one group in 0.5.4.

### Pair agreement

The default `measure="arand"` computes adjusted Rand. Let P and Q count unordered pairs grouped together in the reference and fitted partitions. Let A count pairs grouped together in both and E = PQ / (n(n − 1)/2). The adjusted score is (A − E) / ((P + Q)/2 − E) for a positive denominator.

### Information scores

For contingency counts nᵢⱼ with margins aᵢ and bⱼ, mutual information I sums
(nᵢⱼ/n) log(n nᵢⱼ / (aᵢ bⱼ)) over nonempty cells. Write H for the mean of the two
partition entropies.

- `nmi` returns I/H for positive H.
- `ami` subtracts the fixed-margin expected information from both I and H before taking their ratio.
- `vmeasure` combines homogeneity and completeness by harmonic mean. With equal weights it equals arithmetic NMI.

The scoring functions handle equivalent trivial partitions separately.

## Verification

Two separated groups give a known partition for K-means. A second layout includes
one isolated point for DBSCAN. The reference uses the prescribed partitions and
enumerates label assignments for expected mutual information. All eight output
keys are checked.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/c_evm.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/clustering_and_external_validation_measure.py)

## References

- [Lawrence Hubert, Phipps Arabie (1985). Comparing partitions](https://doi.org/10.1007/BF01908075). Section 2.1, equations (2)–(5).
- [Nguyen Xuan Vinh, Julien Epps, James Bailey (2009). Information theoretic measures for clusterings comparison: is a correction for chance necessary?](https://doi.org/10.1145/1553374.1553511). Equation (27), arithmetic AMI.
- [Nguyen Xuan Vinh, Julien Epps, James Bailey (2010). Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance](https://www.jmlr.org/papers/v11/vinh10a.html). Table 2 and section 4.1.
- [Andrew Rosenberg, Julia Hirschberg (2007). V-Measure: A Conditional Entropy-Based External Cluster Evaluation Measure](https://aclanthology.org/D07-1043/). Section 2, pp. 411–412.
