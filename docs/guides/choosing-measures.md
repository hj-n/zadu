# Choose measures

For a first comparison, try [Trustworthiness and Continuity](../measures/trustworthiness-continuity.md)
for neighborhoods and [Scale-Normalized Stress](../measures/scale-normalized-stress.md)
for distances. They can [favor different embeddings](comparing-embeddings.md).

## Start with the question

Filter by topic, label requirements or support for [per-row scores](local-scores.md).
Open an ID for the formula, parameters, examples and paper.

<div id="measure-filter"></div>

| Measure | Focus | Question and interpretation | Labels | Pointwise |
| --- | --- | --- | :---: | :---: |
| [`tnc`](../measures/trustworthiness-continuity.md)<br>Trustworthiness and Continuity | Neighbors | Which neighbors appear or disappear? Higher scores mean smaller rank penalties. | No | Yes |
| [`mrre`](../measures/mean-relative-rank-error.md)<br>Mean Relative Rank Error | Neighbors | How much do neighbor ranks change? Both ZADU scores are best at 1. | No | Yes |
| [`lcmc`](../measures/local-continuity-meta-criteria.md)<br>Local Continuity Meta-Criteria | Neighbors | How much overlap remains after correcting for chance? Compare at fixed k. | No | Yes |
| [`nd`](../measures/neighbor-dissimilarity.md)<br>Neighbor Dissimilarity | Neighbors | How much does the shared-neighbor graph change? Lower is better. | No | No |
| [`proc`](../measures/procrustes.md)<br>Local Procrustes | Neighbors | Does each local patch retain its shape after alignment? Lower is better. | No | No |
| [`topo`](../measures/topographic-product.md)<br>Topographic Product | Neighbors | How does local geometry change across ranks? Inspect the sign and cutoff together. | No | No |
| [`snc`](../measures/steadiness-cohesiveness.md)<br>Steadiness and Cohesiveness | Groups | Are groups split or merged? Higher is better. Check sampling coverage. | No | Yes |
| [`ca_tnc`](../measures/class-aware-trustworthiness-continuity.md)<br>Class-Aware Trustworthiness and Continuity | Groups | Do changes in neighbors cross class boundaries? Higher is better. | Yes | Yes |
| [`l_tnc`](../measures/label-trustworthiness-and-continuity.md)<br>Label Trustworthiness and Continuity | Groups | Do pairs of classes become easier or harder to separate? Higher is better. | Yes | No |
| [`cadi`](../measures/class-angular-distortion-index.md)<br>Class Angular Distortion Index | Groups | How much does one class’s angular spread change when viewed from another class? Lower is better. | Yes | No |
| [`nh`](../measures/neighborhood-hit.md)<br>Neighborhood Hit | Label agreement | How often do projected neighbors share a label? Higher is better. | Yes | Yes |
| [`dsc`](../measures/distance-consistency.md)<br>Distance Consistency | Label agreement | How often is a point closest to its own class centroid? Higher is better. | Yes | No |
| [`ivm`](../measures/internal-validation-measure.md)<br>Internal Validation Measure | Label agreement | How well do given labels fit the projection? Direction depends on the index. | Yes | No |
| [`c_evm`](../measures/clustering-and-external-validation-measure.md)<br>Clustering and External Validation | Label agreement | Does clustering the projection recover the labels? Higher is better. | Yes | No |
| [`stress`](../measures/stress.md)<br>Normalized Stress | Distances | Are distances preserved in the same units? Lower is better. | No | No |
| [`sn_stress`](../measures/scale-normalized-stress.md)<br>Scale-Normalized Stress | Distances | Are distances preserved after fitting one scale factor? Lower is better. | No | No |
| [`nm_stress`](../measures/non-metric-stress.md)<br>Non-Metric Stress | Distances | Can a monotone fit explain projected distances? Lower is better. | No | No |
| [`pr`](../measures/pearson-r.md)<br>Pearson Correlation | Distances | Are pairwise distances linearly related? Closer to 1 is better. | No | No |
| [`srho`](../measures/spearman-rho.md)<br>Spearman Rank Correlation | Distances | Is the order of pairwise distances preserved? Closer to 1 is better. | No | No |
| [`dtm`](../measures/distance-to-measure.md)<br>Distance-to-Measure | Density and gaps | How much do density shares or distances to a fixed mass change? Lower is better. | No | No |
| [`kl_div`](../measures/kl-divergence.md)<br>Kullback–Leibler Divergence | Density and gaps | How much do density shares or SNE probabilities change? Lower is better. | No | No |
| [`gi`](../measures/gap-index.md)<br>Gap Index | Density and gaps | How much do relative triangle areas change in a 2D scatterplot? Lower is better. | No | No |

## Choose a convention

- Use [Stress](../measures/stress.md) if the coordinates have comparable
  units. For displays where scaling is arbitrary, use
  [Scale-Normalized Stress](../measures/scale-normalized-stress.md).
- For [KL divergence](../measures/kl-divergence.md#sne-and-t-sne), choose
  `method="sne"` for conditional probabilities or `method="tsne"` for
  symmetric pair probabilities. The default compares density shares.
- For [Distance-to-Measure](../measures/distance-to-measure.md#chazal-comparison),
  use `method="chazal"` with an explicit `mass` to compare distances to a fixed
  mass. The default uses the TopoAE density convention.

## Compare neighborhoods and distances

For a first comparison, pair T&C with a distance measure. Using `original` and
`projection` from the [quickstart](../getting-started/quickstart.md):

```python
from zadu import ZADU

specs = [
    {"id": "tnc", "params": {"k": 10}},
    {"id": "sn_stress"},
]
scores = ZADU(specs, original).measure(projection)
```

Use `stress` instead of `sn_stress` if absolute distance scale matters. Add
`gi` when empty regions in a two-dimensional scatterplot are part of your
question. Add class-based measures when class structure is relevant.

## Interpret a comparison

Keep sample selection, preprocessing, and measure parameters fixed when
comparing projections. Changing `k` changes the neighborhood scale being
evaluated. Try several values if conclusions depend on the size of a
neighborhood, and report each value with its result.

A label score can be high even when the projection separates classes that
overlap in the original space. Use a measure that compares both spaces when
making a claim about preservation. Scores from different measures have
different meanings and units; report them separately.

For [reproducibility](reproducibility.md), record the ZADU version, measure parameters, preprocessing,
sample selection, and backend/device/dtype. Set `random_state` for SnC and
`random_seed` for sampled CADI. A single execution worker does not make an unseeded
randomized measure deterministic.
