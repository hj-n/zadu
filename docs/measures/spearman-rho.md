# Spearman Rank Correlation

Spearman correlation measures whether short and long distances keep their relative
order after projection.

`spearman_rho` is signed and ranges from −1 to 1. A perfect positive value means identical distance ranks. The lengths can change nonlinearly. All point pairs participate, so a high score can coexist with poor nearest-neighbor preservation.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "srho"}]
scores = ZADU(specs, original).measure(projection)[0]
```

## Definition

Form two vectors u and v from Euclidean distances in the original and projected spaces. Use the same unordered row pairs i < j once in each vector, excluding self-distances.

Rank each full vector separately from smallest to largest. Equal distances receive
their average rank. For example, two distances occupying positions 3 and 4 both
receive rank 3.5. Zero distances between different rows remain in the ranking.

Apply [Pearson correlation](pearson-r.md) to the two rank vectors. This uses one
global ranking per space. The per-anchor lists used in
[T&C](trustworthiness-continuity.md) answer a different question. At least three
rows and nonconstant distances in both spaces are required.

## Why average ranks matter

For (0, 1, 2) projected to (0, 2, 1), take the row pairs in order
(0, 1), (0, 2), (1, 2).

| Space | Distances | Average ranks |
| --- | --- | --- |
| Input | 1, 2, 1 | 1.5, 3, 1.5 |
| Projection | 2, 1, 1 | 3, 1.5, 1.5 |

The rank correlation is −0.5 under every joint permutation of the
rows. Breaking ties by pair index would let the row order change the
score. The familiar formula based on squared rank differences assumes
there are no ties. Applying it here without a tie correction gives
−0.125. ZADU always uses the correlation of the average ranks.

Since 0.5.0, ZADU excludes the diagonal. For (0, 1, 3) projected to
(0, 3, 1), the three distinct distances reverse their order and the
score is −1. Including the diagonal in both flattened matrices would
give about +0.434.

## Numerical behavior

`srho` has no score parameters and returns one global value. Two
distances tie when their computed values are equal. For example, 1
and √(1 + 2⁻⁵⁶) both round to 1 in float64. If every pair in either
space has the same computed distance, ZADU raises `ValueError`.
When only correlations use a Euclidean distance resource, ZADU can
rescale extreme coordinates by powers of two before taking distances.

For m pairs and average rank R, the centered value 2R − (m + 1)
is an integer. The NumPy paths sum products of these values in
blocks sized to prevent integer overflow and combine the subtotals
with Python integers. The external sorter merges runs before assigning
ranks, so a group of equal distances can span multiple files.

The standalone function accepts a pair of finite, nonnegative,
symmetric `n × n` distance matrices with zero diagonals or precomputed
ordered pair statistics. Supplied distances determine the ties.

## Can every nearest neighbor change?

Yes. Spearman correlation can approach 1 even when every observation
changes its nearest neighbor. Place g groups of three points on a line.
For each group i, starting at zero, add 10i to the coordinates below.
Each column follows the same observation before and after projection.

| Position in group | A | B | C |
| --- | ---: | ---: | ---: |
| Input coordinate offset | 0 | 1 | 3 |
| Projected coordinate offset | 0 | 3 | 1 |
| Nearest input neighbor | B | A | B |
| Nearest projected neighbor | C | C | A |

Each point has a unique closest neighbor at distance 1 or 2. A point
in another group is at least 7 units away. Different pairs can still
have equal lengths, so the global ranking uses average ranks.

| Observations | Spearman correlation | Rows retaining their nearest neighbor |
| ---: | ---: | ---: |
| 6 | 0.725136 | 0/6 |
| 15 | 0.949045 | 0/15 |
| 30 | 0.986416 | 0/30 |
| 60 | 0.996493 | 0/60 |
| 150 | 0.999428 | 0/150 |
| 300 | 0.999856 | 0/300 |

Why does the score rise? Pairs whose group indices differ by k have
lengths between 10k − 3 and 10k + 3 in both spaces. These intervals
never overlap for different k. Each pair can therefore change order
only against other pairs in its own interval. As the number of groups
grows, that interval contains a shrinking fraction of all pairs.

The [Pearson example](pearson-r.md#can-every-nearest-neighbor-change)
moves two triples farther apart. Once the distance ordering stabilizes,
increasing their separation leaves Spearman correlation unchanged.
Here the spacing stays fixed and the number of triples increases.

## Optimizing a projection

With the optional PyTorch dependency, minimize one minus the correlation
between the original average ranks and the projection's soft ranks.

```python
from zadu import ZADU, make_spec

runner = ZADU([make_spec("srho")], original)
projection, history = runner.optimize(
    init="pca", steps=100, temperature=0.05, return_history=True
)
scores = runner.measure(projection)[0]
```

For trainable coordinates `y`, call `runner.loss(y, temperature=0.05).backward()`.
Omit `label` and `objective`. History stores `loss` and `soft_spearman_rho`
at initialization and after each update. Evaluate the exact average-rank
score with `measure()`.

Let m be the number of unordered pairs, d their projected distances and
s their root mean square. With positive temperature τ (default 0.05),
use the following soft rank for pair i.

```text
R[i] = (m + 1)/2 + 0.5 * sum_j clip((d[i] - d[j]) / (τ * s), -1, 1)
```

Equal distances always get equal ranks. When all nonzero distance gaps
exceed τs, the ranks coincide with the exact average ranks. This can
also leave a poor ordering with zero gradient on small datasets. Try a
larger temperature if training stalls. At very high temperatures every
comparison becomes linear, so the projected ranks become an affine
function of distance. Positive temperatures can change the measured score
relative to training history.

The implementation sorts all m distances and sweeps a moving interval
to compute both ranks and their derivatives. Ranking takes O(m log m)
time and O(m) space. It includes the derivative of s, takes zero slope
at the clipping boundaries and uses zero norm derivative for coincident
points. Computation uses CPU float64 and returns first derivatives to
the input tensor's device and dtype. Constant distances in either space
make the correlation undefined.

## Verification

The [Lean proof](https://github.com/hj-n/zadu/tree/12d99b7976baa5aaeb93aeda8ceb9c0bab106090/verification/lean/SRho)
shows that for every ε > 0, all sufficiently large numbers of triples
give 1 − ε < ρ < 1 with zero nearest-neighbor overlap. It accounts for
equal distances throughout.

For each distance the verifier counts strictly smaller and equal entries to obtain
a midrank, then computes centered products. It includes repeated distances and
distinct rows at zero distance. The 12 inputs also cover joint row
permutation, perfect reversal and a nonlinear change that preserves
distance order.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/srho.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/66dbdbceca0bdb1ad13b087966a2e4a4d021dc3b/src/zadu/measures/spearman_rho.py)

## References

- [C. Spearman (1904). The Proof and Measurement of Association between Two Things](https://doi.org/10.2307/1412159). Pages 77–81, correlation of ranks.
- [C. Spearman (July 1906). ‘Footrule’ for Measuring Correlation](https://doi.org/10.1111/j.2044-8295.1906.tb00174.x). Section 5, squared rank differences.
- [Olivier Y. de Vel, Sofianto Li, Danny Coomans (1995). Non-Linear Dimensionality Reduction: A Comparative Performance Analysis](https://proceedings.mlr.press/r0/vel95a.html). Section 3.2, equation (7), distance ranks.
- [SAS Publishing. Corrections Involving the Spearman Correlation Coefficient: Sections 7.1.2 and 7.1.6](https://support.sas.com/publishing/bbu/companion_site/update/57255.pdf#page=1). Section 7.1.2, p. 1, ties.
- [Mateus Espadoto, Rafael M. Martins, Andreas Kerren, Nina S. T. Hirata, Alexandru C. Telea (2021). Toward a Quantitative Survey of Dimension Reduction Techniques](https://doi.org/10.1109/TVCG.2019.2944182). Section 6.2 and Table 5 of the postprint, Shepard goodness.
