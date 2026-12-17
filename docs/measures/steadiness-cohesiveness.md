# Steadiness and Cohesiveness

Steadiness asks whether groups that look cohesive in a projection were already
close in the original data. Cohesiveness asks whether groups that were close
originally stay together.

Higher scores indicate better preservation. Low `steadiness` suggests merging.
Low `cohesiveness` suggests fragmentation. In the development version, the
default scores lie in [0, 1] whenever there is a comparison in that direction.
A direction without comparisons returns `NaN`.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU, make_spec

specs = [make_spec("snc", iteration=30, random_state=42)]
runner = ZADU(specs, original, return_local=True)
(scores,), (local,) = runner.measure(projection)
directions = runner.last_run_info["metrics"][0]["directions"]
print(scores["steadiness"], directions["steadiness"]["total_weight"])
```

The direct function `steadiness_cohesiveness.measure` accepts `return_info=True`.
It returns `(scores, directions)` or `((scores, local), directions)` when
`return_local=True`. Each direction reports `total_weight`, `positive_weight`
and `reason`. A missing comparison in theoretical or paper mode sets
`reason` to `"no_comparable_pairs"`. A measured zero loss gives a score of 1.

## Definition

Build a weighted nearest-neighbor list in each space, excluding the row itself
and breaking distance ties by increasing row index. Give ranks 1 through k
weights k through 1. Take the dot products between rows of weights, zero the
diagonal, and divide by the largest off-diagonal entry in that space. Call
the resulting similarity S. At least one seed must be able to expand in each
space.

For Steadiness, walk in the projection Y and cluster the selected rows in
the original space X. For Cohesiveness, exchange the spaces. HDBSCAN uses
precomputed distances and treats each noise point as a singleton. K-means
uses coordinates.

For each pair of distinct groups A and B in a draw, compute the distance
in each space as `d = 1 / (α + mean Sᵢⱼ)` over all i in A and j in B.
The loss L is `max(dX − dY, 0)` for Steadiness and `max(dY − dX, 0)`
for Cohesiveness. Each comparison has weight `w = |A| × |B|`.
Pool the comparisons across draws within each direction. The score is
`1 − Σ(w × L) / (B × Σw)`, where B is the scale.

| `mode` | Scale B | Included comparisons |
| --- | --- | --- |
| `"theoretical"` (default) | 1 / (α(1 + α)) | All, including zero losses |
| `"paper"` | Largest observed pointwise loss in this direction | All, including zero losses |
| `"legacy"` | Largest observed pointwise loss in this direction | Positive losses only |

With comparisons and zero observed range, paper mode returns 1 for zero
loss. Legacy mode uses the 0.5.4 rank weights k + 1 through 2 and returns
1 if there is no positive loss. All modes use the same tie rule and test
the loss sign via integer cross products. Historical scores can differ
when ordering or rounding affects a comparison.

## Pointwise scores

With `return_local=True`, each direction also reports `strength`, `observations`
and `observed` in input row order. For each included comparison, register
`w × L / B` for every cross-group point pair. Average repeated registrations
of the same point pair, then sum those means over each point's partners to
get its strength. The count includes repeats. The mask marks positive counts.

The [local arrays](../guides/local-scores.md) `local_steadiness` and
`local_cohesiveness` display `1 − strength / max(strength)` independently
in each direction. Observed rows receive 1 when all strengths are zero.
Unobserved rows receive `NaN`. The mean of local scores need not equal
the global score. Legacy mode displays 1 for unobserved rows and multiplies
the normalized strength by `max(1, 2 × (1 − opposite global score))`
before subtraction.

## Sampling controls

| Parameter | Default | Meaning |
| --- | --- | --- |
| `iteration` | 150 | Walks per direction |
| `walk_num_ratio` | 0.3 | Positive walk budget relative to the row count |
| `k` | `None` | Omission and `None` select `floor(sqrt(n))`. Require `2 ≤ k < n` |
| `tie_method` | `"index"` | Increasing row index for equal distances |
| `alpha` | 0.1 | Positive finite distance offset |
| `clustering_strategy` | `"hdbscan"` | Also accepts `"kmeans"` or a fixed count such as `"3-means"`. Here `"dbscan"` is an alias for HDBSCAN |
| `random_state` | `None` | Set an integer seed to repeat the sampling |
| `n_jobs` | 1 | Iteration workers |

Use the same settings across projections. Repeat across seeds to assess sampling
variability.

## How the scale affects the score

A negative global score can occur when the largest pointwise distance change
is used as the denominator. The group distance takes a reciprocal **after**
averaging similarities. Its change can exceed every individual pointwise change.

Compare the same two groups under both scales. With five points, k = 3 and α = 0.1,
the group distance decreases by 620/1067.

| Reference scale | Denominator | Steadiness |
| --- | ---: | ---: |
| Largest observed pointwise decrease | 35/62 | −219/7469 ≈ −0.0293 |
| Theoretical maximum change | 100/11 | 454/485 ≈ 0.9361 |

Holding the groups fixed and swapping the spaces gives the same example for Cohesiveness. For any α > 0,
similarities in [0, 1] imply that 1/(α(1 + α)) bounds every group distance
change. Dividing by this theoretical maximum keeps both global scores in
[0, 1] whenever each direction has positive total comparison weight.

To reproduce the Steadiness comparison through the sampler, use the following
five rows in the same order.

```python
import numpy as np
from zadu.measures import steadiness_cohesiveness as snc

x = np.array([124., 30, 9, 146, 128])[:, None]
y = np.array([29., 30, 166, 41, 7])[:, None]
options = dict(k=3, iteration=1, clustering_strategy="2-means", random_state=3)
for mode in ("theoretical", "paper"):
    print(mode, snc.measure(x, y, mode=mode, **options)["steadiness"])
```

## Verification

The verifier observes the row IDs and partition labels from each sampled walk. It
rebuilds weighted similarities, cluster distances, global scores and both local
arrays with a separate calculation. Walk sampling and cluster fitting are shared
inputs.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/snc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/fee8f571b6731362cfb3915e62a4ce01137999dd/src/zadu/measures/steadiness_cohesiveness.py)

[Loss and pointwise calculations](https://github.com/hj-n/zadu/blob/fee8f571b6731362cfb3915e62a4ce01137999dd/src/zadu/kernels/snc.py)

## References

- [Hyeon Jeon, Hyung-Kwon Ko, Jaemin Jo, Youngtaek Kim, Jinwook Seo (2022). Measuring and Explaining the Inter-Cluster Reliability of Multidimensional Projections](https://doi.org/10.1109/TVCG.2021.3114833). Section 4.2.3 and the pointwise construction on pp. 4–5 of the manuscript.
