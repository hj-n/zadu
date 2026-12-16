# Neighbor Dissimilarity

Neighbor Dissimilarity compares how many neighbors each pair of rows has in
common. A pair can share many neighbors even when the two rows are outside each
other’s nearest-neighbor lists.

`neighbor_dissimilarity` is nonnegative. Zero means that the two shared-neighbor count matrices agree. Different graphs can produce the same counts. Compare scores at fixed sample count and `k`.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "nd", "params": {"k": 10}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Use an integer `1 <= k < n`. The default is `k=20`. Each row excludes itself. Equal distances are ordered by row index.

## Definition

In each space, connect i and j if either row selects the other among its k nearest
neighbors. Give every edge weight 1. For the resulting undirected graph, let Sᵢⱼ
count the neighbors shared by i and j. Set the diagonal to zero.

Compute D = (S<sub>X</sub> − S<sub>Y</sub>)/k. Keep the positive entries in one matrix and the magnitudes of the negative entries in another, setting all other entries to zero. The score is the larger of their Frobenius norms. Each norm includes both halves of the matrix.

## What zero means

ND is zero exactly when every pair of distinct rows shares the same
number of neighbors in both spaces. The identities of those neighbors
can change completely.

For example, consider the following aligned observations at `k=1`.

| Row | Original coordinate | Projected coordinate | Original nearest row | Projected nearest row |
| --- | ---: | ---: | --- | --- |
| A | 0 | 0 | B | C |
| B | 1 | 7 | A | D |
| C | 7 | 1 | D | A |
| D | 9 | 9 | C | B |

All four nearest neighbors change. Each space consists of two mutual
pairs, so no two distinct rows share a neighbor. Both shared-neighbor
matrices have only zeros after clearing the diagonals. ND is exactly
zero, with no ties in either space. To measure overlap between the
actual neighbor lists, see [LCMC](local-continuity-meta-criteria.md).

## Verification

The [Lean proof and counterexample](https://github.com/hj-n/zadu/tree/codex/tnc-verification/verification/lean/ND)
cover both the directed binary graph in equation (3) and the undirected
union used by ZADU 0.5.4. The 2.0 reference uses the directed graph by
default. The released API checks use the undirected union and require
zero scores to match exactly.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/nd.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/neighbor_dissimilarity.py)

## References

- [Takanori Fujiwara, Yun-Hsin Kuo, Anders Ynnerman, Kwan-Liu Ma (2023). Feature Learning for Nonlinear Dimensionality Reduction toward Maximal Extraction of Hidden Patterns](https://doi.org/10.1109/PacificVis56936.2023.00021). Section 5.2.1, equation (3), shared-neighbor dissimilarity.
