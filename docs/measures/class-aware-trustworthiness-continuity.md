# Class-Aware Trustworthiness and Continuity

Class-aware T&C measures two changes in local class structure. One brings
different classes together. The other separates members of the same class.

`ca_trustworthiness` penalizes newly close neighbors from other classes. `ca_continuity` penalizes lost neighbors of the same class. Both range from 0 to 1, with 1 best. Neighbor changes outside these two categories carry no penalty. Use at least two classes.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "ca_tnc", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection, label=labels)[0]
```

Use an integer `1 <= k < n / 2`. The default is `k=20`. Each row excludes itself. Equal distances are ordered by row index. Supply one label per row.

Set `return_local=True` on the runner for `local_ca_trustworthiness` and `local_ca_continuity`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

Construct the two top-k sets and ranks as in
[T&C](trustworthiness-continuity.md#definition). Select neighbors across all
classes before applying the label filters.

For each anchor, sum original rank minus k over gained neighbors with a different
label. Separately sum projected rank minus k over lost neighbors with the same
label. Convert each penalty P to a row score 1 − P/b, where b = k(2n − 3k − 1)/2.
Average each direction over rows.

The class filter changes the summed terms. The divisor still uses the total number
of rows.

## Verification

The reference forms the gained and lost sets explicitly, filters by label and
checks both local arrays as well as both means.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/ca_tnc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/class_aware_trustworthiness_continuity.py)

## References

- [Benoît Colange, Jaakko Peltonen, Michael Aupetit, Denys Dutykh, Sylvain Lespinats (2020). Steering Distortions to Preserve Classes and Neighbors in Supervised Dimensionality Reduction](https://proceedings.neurips.cc/paper/2020/hash/99607461cdb9c26e2bd5f31b12dcf27a-Abstract.html). Section 3.3, equations (4) and (5), pp. 4–5.
- [Jarkko Venna (2007). Dimensionality Reduction for Visual Exploration of Similarity Structures](https://aaltodoc.aalto.fi/handle/123456789/2875). Section 3.3, pp. 40–41, rank-penalty bounds.
