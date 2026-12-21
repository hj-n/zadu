<h1 align="center">ZADU</h1>
<p align="center"><b>A</b>-to-<b>Z</b> Python library for eval<b>U</b>ating <b>D</b>imensionality reduction</p>

<p align="center">
  <a href="https://pypi.org/project/zadu/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zadu"></a>
  <a href="https://github.com/hj-n/zadu/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/hj-n/zadu/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://hyeonword.com/zadu/"><img alt="Documentation" src="https://img.shields.io/badge/docs-GitHub%20Pages-4051b5"></a>
</p>

ZADU is a Python library for evaluating how faithfully a low-dimensional
embedding represents the original data. Its 22 measures let you compare
how well different embeddings preserve neighborhoods, distances, and group
structure. Pointwise scores help you find where a projection brings distant
points together or separates close neighbors. With PyTorch, you can also
refine an embedding or train an encoder using 20 of the 22 measures.

Jeon et al. introduced ZADU at **IEEE VIS 2023** in
[ZADU: A Python Library for Evaluating the Reliability of Dimensionality Reduction Embeddings](https://doi.org/10.1109/VIS54172.2023.00048).

**[Documentation](https://hyeonword.com/zadu/)** ·
**[Training](#optimize-an-embedding)** ·
**[Measures](#supported-measures)** ·
**[Verification](#verification)** ·
**[0.6.1 release notes](docs/releases/0.6.1.md)**

## Installation

```bash
python -m pip install zadu
```

All 22 measures run on CPU with NumPy and SciPy. ZADU requires Python 3.10+.

| Optional package | Supported environment |
| --- | --- |
| `zadu[torch]` | PyTorch on CPU, CUDA, or Apple MPS |
| `zadu[mlx]` | MLX on Apple Silicon Macs, CPU or GPU |
| `zadu[vis]` | Matplotlib for [visualizing pointwise scores](docs/guides/visualization.md) |

For evaluation, select an optional backend in `ExecutionConfig`. Device support
varies by operation. See the [backend guide](docs/backends.md).

## Quick start

Which 2D embedding better preserves a Swiss roll? Compare the same 800 points
with PCA and Isomap. Color tracks position along the roll.

![The 3D Swiss roll, its overlapping layers in PCA, and the strip unfolded by Isomap](docs/assets/swiss-roll.png)

```python
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from zadu import ZADU, make_spec

X, _ = make_swiss_roll(n_samples=800, random_state=42)
pca = PCA(n_components=2).fit_transform(X)
isomap = Isomap(n_neighbors=10, eigen_solver="dense").fit_transform(X)

specs = [make_spec("tnc", k=15), make_spec("sn_stress")]
runner = ZADU(specs, X)
scores = runner.measure_many([pca, isomap])

for name, (tnc, stress) in zip(["PCA", "Isomap"], scores):
    print(name, tnc, stress)
```

| Embedding | Trustworthiness ↑ | Continuity ↑ | Scale-normalized stress ↓ |
| --- | ---: | ---: | ---: |
| PCA | 0.933 | 0.990 | **0.239** |
| Isomap | **0.999** | **0.999** | 0.545 |

**Isomap preserves neighborhoods better** in this example. Its higher
trustworthiness and continuity scores mean smaller rank penalties for
points that enter or leave the 15 nearest neighbors.
**PCA preserves straight-line distances better** after fitting one scale
factor. Unrolling the surface separates points on adjacent layers that
were close in 3D.

For one embedding, call `runner.measure(pca)`. Keep rows in the same order
as `X`. Results follow the order of `specs`.

## Optimize an embedding

Start from the PCA coordinates above and refine the 15-neighbor relationships.
The experimental training API requires [ZADU 0.6.1 with PyTorch](docs/getting-started/installation.md#training-with-pytorch).
Install it with `python -m pip install "zadu[torch]==0.6.1"`.

```py
trainer = ZADU([make_spec("tnc", k=15)], X)
refined = trainer.optimize(init=pca, steps=200, lr=0.1)
print(runner.measure(refined))
```

Here, trustworthiness rises from 0.933 to **0.997**, while continuity
falls from 0.990 to **0.988**. The optimizer minimizes the average of
two smoothed penalties. Check each score with `measure()` to see what
changed.

[Choose a direction or train a PyTorch encoder](docs/guides/training.md) ·
[Supported losses and devices](docs/measures/index.md#experimental-training-api)

## Supported measures

Choose a measure by the [structure you want to preserve](docs/guides/choosing-measures.md).
All measures except `snc` and `c_evm` support [training](docs/guides/training.md).
**Labels** marks measures that require a class label per row.
**Pointwise** marks measures that return per-row scores with `return_local=True`.
Select a measure for its formula, parameters, range, and sources.

<!-- BEGIN measures -->

| Category | Measure | ID | Labels | Pointwise |
| --- | --- | --- | :---: | :---: |
| Local | [Trustworthiness and Continuity](docs/measures/trustworthiness-continuity.md) | `tnc` |  | ✓ |
|  | [Mean Relative Rank Error](docs/measures/mean-relative-rank-error.md) | `mrre` |  | ✓ |
|  | [Local Continuity Meta-Criteria](docs/measures/local-continuity-meta-criteria.md) | `lcmc` |  | ✓ |
|  | [Neighborhood Hit](docs/measures/neighborhood-hit.md) | `nh` | ✓ | ✓ |
|  | [Neighbor Dissimilarity](docs/measures/neighbor-dissimilarity.md) | `nd` |  |  |
|  | [Class-Aware Trustworthiness and Continuity](docs/measures/class-aware-trustworthiness-continuity.md) | `ca_tnc` | ✓ | ✓ |
|  | [Local Procrustes](docs/measures/procrustes.md) | `proc` |  |  |
| Cluster | [Steadiness and Cohesiveness](docs/measures/steadiness-cohesiveness.md) | `snc` |  | ✓ |
|  | [Distance Consistency](docs/measures/distance-consistency.md) | `dsc` | ✓ |  |
|  | [Internal Validation Measure](docs/measures/internal-validation-measure.md) | `ivm` | ✓ |  |
|  | [Clustering and External Validation](docs/measures/clustering-and-external-validation-measure.md) | `c_evm` | ✓ |  |
|  | [Label Trustworthiness and Continuity](docs/measures/label-trustworthiness-and-continuity.md) | `l_tnc` | ✓ |  |
|  | [Class Angular Distortion Index](docs/measures/class-angular-distortion-index.md) | `cadi` | ✓ |  |
| Global | [Normalized Stress](docs/measures/stress.md) | `stress` |  |  |
|  | [Scale-Normalized Stress](docs/measures/scale-normalized-stress.md) | `sn_stress` |  |  |
|  | [Non-Metric Stress](docs/measures/non-metric-stress.md) | `nm_stress` |  |  |
|  | [Kullback–Leibler Divergence](docs/measures/kl-divergence.md) | `kl_div` |  |  |
|  | [Distance-to-Measure](docs/measures/distance-to-measure.md) | `dtm` |  |  |
|  | [Topographic Product](docs/measures/topographic-product.md) | `topo` |  |  |
|  | [Pearson Correlation](docs/measures/pearson-r.md) | `pr` |  |  |
|  | [Spearman Rank Correlation](docs/measures/spearman-rho.md) | `srho` |  |  |
| Regional | [Gap Index](docs/measures/gap-index.md) | `gi` |  |  |

<!-- END measures -->

## Verification

<!-- BEGIN verification -->

| Evidence | Coverage |
| --- | ---: |
| Measures checked against their sources | 22/22 |
| Measures with selected properties proved in Lean 4 | 21/22 |
| Numerical comparisons within tolerance | 772 |

<!-- END verification -->

For example, the [Trustworthiness and Continuity proofs](verification/lean/README.md) show that both
scores lie in [0, 1] and that exchanging the two spaces swaps the scores.
Lean checks mathematical properties of the definitions. Separate numerical
checks compare both the standalone Python functions and the NumPy runner
with reference values. Each test input counts once for each interface.

[See the scope and tolerances for each measure](docs/correctness/index.md) ·
[Reproduce the checks](verification/README.md)

## More examples

These examples use the data and projections from the quick start.

<details>
<summary>Find points with the least trustworthy neighborhoods</summary>

```python
local_runner = ZADU(specs, X, return_local=True)
global_scores, local_scores = local_runner.measure(pca)
print(local_scores[0]["local_trustworthiness"].argsort()[:5])
```

The five indices identify rows of `X` and `pca`. Measures without
[pointwise scores](docs/guides/local-scores.md) return `None` in the local list.

</details>

<details>
<summary>Evaluate a projection with class labels</summary>

```python
from sklearn.datasets import load_iris

iris, labels = load_iris(return_X_y=True)
projection = PCA(n_components=2).fit_transform(iris)
labeled = ZADU([make_spec("nh", k=10)], iris)
print(labeled.measure(projection, label=labels))
```

Neighborhood Hit measures how often projected neighbors share the same label.

</details>

<details>
<summary>Read results one embedding at a time</summary>

```python
for item in runner.iter_measure_many([pca, isomap]):
    print(item.index, item.result)
```

See [evaluating many projections](docs/guides/many-projections.md) for
iterators and shared labels.

</details>

## Upgrading from 0.5.4

ZADU 0.6.0 changes several defaults, including how T&C
handles tied distances and how MRRE scales rank errors. Before comparing
scores with 0.5.4, review the [migration guide](docs/guides/migration.md)
and evaluate all projections with the same version and settings. See the
[release notes](docs/releases/0.6.0.md) for new scoring options.

## Contributing

To propose a distortion measure, provide its name, paper, and an optional
reference implementation through the
[metric proposal form](https://github.com/hj-n/zadu/issues/new?template=metric-proposal.yml).
See [CONTRIBUTING.md](CONTRIBUTING.md) for development and correctness
requirements.

<details>
<summary><strong>Citation</strong></summary>

### Original paper

If you use ZADU in your research, please cite our IEEE VIS 2023 paper
using the BibTeX entry below.

```bibtex
@INPROCEEDINGS{jeon23vis,
  author={Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook},
  booktitle={2023 IEEE Visualization and Visual Analytics (VIS)},
  title={ZADU: A Python Library for Evaluating the Reliability of Dimensionality Reduction Embeddings},
  year={2023},
  pages={196--200},
  doi={10.1109/VIS54172.2023.00048}
}
```

### Software releases

Please also cite the exact ZADU version you used. Choose the corresponding
release below and copy its BibTeX entry. Each software citation
retains the original ZADU authors and cumulatively adds major contributors
whose work is included in that or an earlier release.

<!-- zadu-citation-latest: 0.6.1 -->

<details>
<summary><strong>ZADU 0.6.1</strong></summary>

```bibtex
@software{zadu_0_6_1,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru and Ros, Jaume},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.6.1},
  year = {2026},
  month = dec,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.6.1}
}
```

</details>

<details>
<summary><strong>ZADU 0.6.0</strong></summary>

```bibtex
@software{zadu_0_6_0,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru and Ros, Jaume},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.6.0},
  year = {2026},
  month = dec,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.6.0}
}
```

</details>

<details>
<summary><strong>ZADU 0.5.4</strong></summary>

```bibtex
@software{zadu_0_5_4,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru and Ros, Jaume},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.5.4},
  year = {2026},
  month = sep,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.5.4}
}
```

</details>

<details>
<summary><strong>ZADU 0.5.3</strong></summary>

```bibtex
@software{zadu_0_5_3,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru and Ros, Jaume},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.5.3},
  year = {2026},
  month = aug,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.5.3}
}
```

</details>

<details>
<summary><strong>ZADU 0.5.2</strong></summary>

```bibtex
@software{zadu_0_5_2,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru and Ros, Jaume},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.5.2},
  year = {2026},
  month = aug,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.5.2}
}
```

</details>

<details>
<summary><strong>ZADU 0.5.1</strong></summary>

```bibtex
@software{zadu_0_5_1,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru and Ros, Jaume},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.5.1},
  year = {2026},
  month = aug,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.5.1}
}
```

</details>

<details>
<summary><strong>ZADU 0.5.0</strong></summary>

```bibtex
@software{zadu_0_5_0,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru and Ros, Jaume},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.5.0},
  year = {2026},
  month = aug,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.5.0}
}
```

</details>

<details>
<summary><strong>Earlier releases (0.1.0-0.4.2)</strong></summary>

<details>
<summary><strong>ZADU 0.4.2</strong></summary>

```bibtex
@software{zadu_0_4_2,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.4.2},
  year = {2026},
  month = may,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.4.2}
}
```

</details>

<details>
<summary><strong>ZADU 0.4.1</strong></summary>

```bibtex
@software{zadu_0_4_1,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas and Gunaratne, Kaviru},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.4.1},
  year = {2026},
  month = feb,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.4.1}
}
```

</details>

<details>
<summary><strong>ZADU 0.3.1</strong></summary>

```bibtex
@software{zadu_0_3_1,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.3.1},
  year = {2025},
  month = nov,
  url = {https://pypi.org/project/zadu/0.3.1/}
}
```

</details>

<details>
<summary><strong>ZADU 0.3.0</strong></summary>

```bibtex
@software{zadu_0_3_0,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L. and Heine, Lukas},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.3.0},
  year = {2025},
  month = aug,
  url = {https://github.com/hj-n/zadu/releases/tag/v0.3.0}
}
```

</details>

<details>
<summary><strong>ZADU 0.2.1</strong></summary>

```bibtex
@software{zadu_0_2_1,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong and Miller, Jacob L.},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.2.1},
  year = {2025},
  month = may,
  url = {https://pypi.org/project/zadu/0.2.1/}
}
```

</details>

<details>
<summary><strong>ZADU 0.2.0</strong></summary>

```bibtex
@software{zadu_0_2_0,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook and Kim, Minhyeong},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.2.0},
  year = {2024},
  month = jul,
  url = {https://pypi.org/project/zadu/0.2.0/}
}
```

</details>

<details>
<summary><strong>ZADU 0.1.1</strong></summary>

```bibtex
@software{zadu_0_1_1,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.1.1},
  year = {2023},
  month = oct,
  url = {https://pypi.org/project/zadu/0.1.1/}
}
```

</details>

<details>
<summary><strong>ZADU 0.1.0</strong></summary>

```bibtex
@software{zadu_0_1_0,
  author = {Jeon, Hyeon and Cho, Aeri and Jang, Jinhwa and Lee, Soohyun and Hyun, Jake and Ko, Hyung-Kwon and Jo, Jaemin and Seo, Jinwook},
  title = {{ZADU: A Python Toolkit for Evaluating the Reliability of Dimensionality Reduction Projections}},
  version = {0.1.0},
  year = {2023},
  month = may,
  url = {https://pypi.org/project/zadu/0.1.0/}
}
```

</details>

</details>

Each metric's original literature and later additions are credited in the
[measure reference](https://hyeonword.com/zadu/measures/).

</details>
