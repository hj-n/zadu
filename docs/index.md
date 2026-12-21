---
hide:
  - navigation
  - toc
---

# ZADU

Evaluate how well a low-dimensional embedding preserves the original data.
Compare neighborhoods, distances and groups across projections, or locate
distortions point by point. With PyTorch, you can also
[refine a projection or train an encoder](guides/training.md).

[Run the quickstart](getting-started/quickstart.md){ .md-button .md-button--primary }
[Choose a measure](guides/choosing-measures.md){ .md-button }

[What’s new in 0.6.1](releases/0.6.1.md) ·
[Upgrading from 0.5.4](guides/migration.md)

## What does an embedding preserve?

![The same 800 points on a 3D Swiss roll, projected with PCA and unfolded by Isomap](assets/swiss-roll.png)

In this example, **Isomap preserves neighborhoods better**. PCA keeps
straight-line distances closer to their original proportions. Color tracks
position along the roll.

| Embedding | Trustworthiness ↑ | Continuity ↑ | Scale-normalized stress ↓ |
| --- | ---: | ---: | ---: |
| PCA | 0.933 | 0.990 | **0.239** |
| Isomap | **0.999** | **0.999** | 0.545 |

[Reproduce the comparison](guides/comparing-embeddings.md) ·
[Inspect individual points](guides/local-scores.md) ·
[Plot local scores](guides/visualization.md)

## Work with ZADU

| Task | Where to start |
| --- | --- |
| Evaluate your first embedding | [Install](getting-started/installation.md) · [Quickstart](getting-started/quickstart.md) · [Runner API](reference/zadu.md) |
| Train with PyTorch | [Refine an embedding](guides/training.md) · [Train an encoder](guides/training.md#train-an-encoder) · [Supported objectives](measures/index.md#experimental-training-api) |
| Look up a measure | [All 22 measures](measures/index.md) · [Pointwise keys](measures/index.md#pointwise-return-keys) · [Direct calls](reference/direct-measures.md) |
| Compare many embeddings | [Batch and streaming](guides/many-projections.md) · [Memory budgets](guides/execution.md) · [Devices](backends.md) |
| Report a result | [Reproducibility](guides/reproducibility.md) · [Numerical checks and Lean proofs](correctness/index.md) · [Benchmarks](performance/0.6.0-benchmarks.md) |
| Contribute | [Suggest a measure](development/contributing.md) · [Implement a measure](development/adding-a-measure.md) |

## Citation

If you use ZADU in your research, please cite the **IEEE VIS 2023** paper
[ZADU: A Python Library for Evaluating the Reliability of Dimensionality Reduction Embeddings](https://doi.org/10.1109/VIS54172.2023.00048)
by Jeon et al. and the [software version you used](https://github.com/hj-n/zadu#software-releases).
Each [measure guide](measures/index.md) also credits its original sources.
