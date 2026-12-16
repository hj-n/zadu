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

## Verification

The [Lean proof](https://github.com/hj-n/zadu/tree/codex/tnc-verification/verification/lean/SRho)
shows that for every ε > 0, all sufficiently large numbers of triples
give 1 − ε < ρ < 1 with zero nearest-neighbor overlap. It accounts for
equal distances throughout.

For each distance the verifier counts strictly smaller and equal entries to obtain
a midrank, then computes centered products. It includes repeated distances and
distinct rows at zero distance.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/srho.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/spearman_rho.py)

## References

- [C. Spearman (1904). The Proof and Measurement of Association between Two Things](https://doi.org/10.2307/1412159). Pages 77–81, correlation of ranks.
- [C. Spearman (July 1906). ‘Footrule’ for Measuring Correlation](https://doi.org/10.1111/j.2044-8295.1906.tb00174.x). Section 5, squared rank differences.
- [Olivier Y. de Vel, Sofianto Li, Danny Coomans (1995). Non-Linear Dimensionality Reduction: A Comparative Performance Analysis](https://proceedings.mlr.press/r0/vel95a.html). Section 3.2, equation (7), distance ranks.
- [SAS Publishing. Corrections Involving the Spearman Correlation Coefficient: Sections 7.1.2 and 7.1.6](https://support.sas.com/publishing/bbu/companion_site/update/57255.pdf#page=1). Section 7.1.2, p. 1, ties.
