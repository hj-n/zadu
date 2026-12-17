# Steadiness and Cohesiveness

Steadiness asks whether groups that look cohesive in a projection were already
close in the original data. Cohesiveness asks whether groups that were close
originally stay together.

Higher scores indicate better preservation, with 1 the target. Low `steadiness` suggests merging. Low `cohesiveness` suggests fragmentation. Interpret the two values together. A direction with no contributing cluster pairs receives 1, so a perfect score alone gives no information about how many pairs were sampled.

## Usage

Use the aligned arrays from the [quickstart](../getting-started/quickstart.md).

```python
from zadu import ZADU

specs = [{"id": "snc", "params": {"iteration": 30, "random_state": 42}}]
scores = ZADU(specs, original).measure(projection)[0]
```

Set `return_local=True` on the runner for `local_steadiness` and `local_cohesiveness`. Each [pointwise array](../guides/local-scores.md) follows input row order.

## Definition

Build a weighted nearest-neighbor list in each space. In 0.5.4 the neighbor at
rank r receives weight k + 2 − r. Take the dot products between rows of weights,
zero the diagonal, and divide by the largest positive entry in that space. Call
the resulting similarity S.

For Steadiness, take a random walk in the projection and cluster the selected rows
in the original space. For Cohesiveness, exchange the spaces. For two resulting
groups A and B, compute distance as 1 / (mean Sᵢⱼ + α) across all i in A and j in
B.

The Steadiness loss is the positive part of original distance minus projected
distance. Reverse the subtraction for Cohesiveness. Divide each positive loss by
the largest pointwise change in its direction, weight it by |A| × |B| and subtract
the weighted mean over positive losses from 1. Pointwise scores summarize the
recorded incident losses. Their average need not equal the global score.

## Sampling controls

| Parameter | Default | Meaning |
| --- | --- | --- |
| `iteration` | 150 | Walks per direction |
| `walk_num_ratio` | 0.3 | Walk length relative to sample count |
| `k` | `None` | Omitting this option or passing `None` selects the integer part of the square root of the row count |
| `alpha` | 0.1 | Positive distance offset |
| `clustering_strategy` | `dbscan` | HDBSCAN on precomputed distances, or use `kmeans` or a fixed count such as `3-means` |
| `random_state` | `None` | Set an integer seed to repeat the sampling |
| `n_jobs` | 1 | Iteration workers |

Use the same settings across projections. Repeat across seeds to assess sampling
variability.

## How the scale affects the score

A negative global score can occur when the largest pointwise distance change
is used as the denominator. The group distance takes a reciprocal **after**
averaging similarities. Its change can exceed every individual pointwise change.

For example, the 2.0 reference calculation uses one-based ranks and compares
the same two groups under both scales. With five points, k = 3 and α = 0.1,
the group distance decreases by 620/1067.

| Reference scale | Denominator | Steadiness |
| --- | ---: | ---: |
| Largest observed pointwise decrease | 35/62 | −219/7469 ≈ −0.0293 |
| Theoretical maximum change | 100/11 | 454/485 ≈ 0.9361 |

Swapping the spaces gives the same example for Cohesiveness. For any α > 0,
similarities in [0, 1] imply that 1/(α(1 + α)) bounds every group distance
change. Dividing by this theoretical maximum keeps both global scores in
[0, 1] whenever each direction has positive total comparison weight.
These scales are compared in the verification project. Version 0.5.4 uses
the rank and aggregation conventions described above and has no scale selector.

## Verification

The verifier observes the row IDs and partition labels from each sampled walk. It
rebuilds weighted similarities, cluster distances, global scores and both local
arrays with a separate calculation. Walk sampling and cluster fitting are shared
inputs.

The [verification table](../correctness/index.md#measures) reports the measured error
across both execution paths. See `verification/results/snc.json` in the source checkout
for individual results.

[Python implementation](https://github.com/hj-n/zadu/blob/1ec9dcec05954d50d01b9a97bb45e39d3a54206b/src/zadu/measures/steadiness_cohesiveness.py)

## References

- [Hyeon Jeon, Hyung-Kwon Ko, Jaemin Jo, Youngtaek Kim, Jinwook Seo (2022). Measuring and Explaining the Inter-Cluster Reliability of Multidimensional Projections](https://doi.org/10.1109/TVCG.2021.3114833). Section 4.2.3 and the pointwise construction on pp. 4–5 of the manuscript.
