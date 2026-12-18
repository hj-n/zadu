<p align="center">
  <h2 align="center">ZADU</h2>
  <p align="center"><b>A</b>-to-<b>Z</b> Python library for eval<b>U</b>ating <b>D</b>imensionality reduction</p>
</p>

<p align="center">
  <a href="https://pypi.org/project/zadu/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zadu"></a>
  <a href="https://github.com/hj-n/zadu/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/hj-n/zadu/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://hyeonword.com/zadu/"><img alt="Documentation" src="https://img.shields.io/badge/docs-GitHub%20Pages-4051b5"></a>
</p>

ZADU evaluates how faithfully a dimensionality-reduction projection preserves
its original data. It provides 22 local, cluster-level, global, and gap-based
distortion measures through a Python interface. Evaluate one projection,
compare several projections of the same samples, or inspect pointwise scores.

**[Documentation](https://hyeonword.com/zadu/)** ·
**[Measure reference](https://hyeonword.com/zadu/measures/)** ·
**[Performance report](https://hyeonword.com/zadu/performance/0.5.1-acceleration-report/)** ·
**[ZADU paper](https://doi.org/10.1109/VIS54172.2023.00048)**

## Installation

```bash
python -m pip install zadu
```

Visualization is optional:

```bash
python -m pip install "zadu[vis]"
```

See the [installation guide](https://hyeonword.com/zadu/getting-started/installation/)
for optional MLX and PyTorch backends.

## Quick start

```python
import numpy as np
from zadu import ZADU

rng = np.random.default_rng(0)
original = rng.normal(size=(200, 16))
projection = original[:, :2] + 0.05 * rng.normal(size=(200, 2))

specs = [
    {"id": "tnc", "params": {"k": 20}},
    {"id": "mrre", "params": {"k": 20}},
]

scores = ZADU(specs, original).measure(projection)
print(scores)
```

Results follow the order of `specs`. T&C reports `trustworthiness` and
`continuity`; MRRE reports `mrre_false` and `mrre_missing`. For all four outputs,
1 is best. Keep sample rows aligned between `original` and `projection`.
In the development version, T&C and class-aware T&C average over shared tie priorities by
default. Set `tie_method="index"` for the 0.5.4 row ID policy.
MRRE, LCMC and NH always use `tie_method="index"`. MRRE defaults to `normalization="theoretical"`
for scores in [0, 1]. Set `normalization="paper"` for the 0.5.4 divisor,
which can yield negative scores.

[Neighbor Dissimilarity](docs/measures/neighbor-dissimilarity.md) now
defaults to a directed binary graph. To retain the 0.5.4 union graph,
set `graph_mode="undirected"`. Both modes break ties by row index.

[Local Procrustes](docs/measures/procrustes.md) fits each original
neighborhood to the projection of those same rows. Use `2 <= k < n`
and `tie_method="index"`. Smaller residuals indicate a closer fit.

[Distance Consistency](docs/measures/distance-consistency.md) uses
`tie_method="strict"` by default. A point passes only if its own centroid
is strictly closer than all rivals. Set `tie_method="first_label"` to
choose the first sorted label on ties.

[Label T&C](docs/measures/label-trustworthiness-and-continuity.md)
compares class pairs using strict DSC by default. Choose `dsc_scale="author"`
for the research code’s DSC scale. The development version replaces
`cvm="ch_btw"` with `cvm="ch_a"`, the deterministic adjusted
Caliński–Harabasz score from [Jeon et al. (2025)](https://doi.org/10.1109/TPAMI.2025.3548011).
Recompute historical comparisons before combining results.

[Internal validation](docs/measures/internal-validation-measure.md)
scores a fixed labeling on the projection. Choose Silhouette (default),
Caliński–Harabasz or Davies–Bouldin. The development version accepts
`p` for centroid distances and `q` for the radius power mean with
`measure="davies_bouldin"`.

[Clustering and external validation](docs/measures/clustering-and-external-validation-measure.md)
fits K-means by default. In the development version, DBSCAN excludes
predicted noise from scoring by default. Check the retained fraction
when comparing projections. Use `noise_policy="as_cluster"` for the
0.5.4 noise policy.

[Steadiness and Cohesiveness](docs/measures/steadiness-cohesiveness.md)
uses all sampled group pairs and a theoretical bound by default in development.
Use `mode="paper"` for the observed pointwise scale or `mode="legacy"`
for the 0.5.4 scoring conventions. Check sampling coverage before comparing
local scores. Unobserved rows in the first two modes receive `NaN`.

[Class Angular Distortion Index](docs/measures/class-angular-distortion-index.md)
samples eligible triples uniformly in the development version, with 40 draws
per row by default. Use `sampling="exact"` for the full mean or
`sampling="legacy"` for the 0.5.4 conventions. The paper scale multiplies
the uniform or exact unit score by four.

[Distance-to-Measure](docs/measures/distance-to-measure.md) keeps the
TopoAE density comparison by default. In development, choose
`method="chazal"` with an explicit `mass` to compare pointwise distances
after scaling each space by its diameter.

[KL divergence](docs/measures/kl-divergence.md) defaults to density
shares. The development version also offers `method="sne"` for the sum of
conditional KL scores and `method="tsne"` for symmetric pair probabilities.
Use `scale="optimal"` with t-SNE to compare projections across scales.

[Pearson correlation](docs/measures/pearson-r.md) measures the linear
association between corresponding pair distances. The development version
rechecks nearly constant distances from the coordinates. Even a score
close to 1 can accompany a change in every nearest neighbor.

[Spearman correlation](docs/measures/spearman-rho.md) compares the
global order of pair distances. Equal computed distances receive their
average rank. The development version accumulates rank products as
integers even when sorting on disk.

[Normalized Stress](docs/measures/stress.md) compares lengths in the
same units. Tripling every projected distance gives a score of 2.
The development version preserves the relative scale when working
with very large or very small coordinates.

[Scale-Normalized Stress](docs/measures/scale-normalized-stress.md)
fits one positive scale to the whole projection. Tripling every length
gives zero because a scale of one third restores all distances. The
development version evaluates the residual directly in a second pass.

[Non-Metric Stress](docs/measures/non-metric-stress.md) measures how
well projected lengths follow the original distance order. Equal original
distances share one fitted length by default. In the development version,
use `make_spec("nm_stress", ties="primary")` to let those lengths differ.

[Topographic Product](docs/measures/topographic-product.md) averages
signed log products through `k=20` by default. Use `make_spec("topo", k=None)`
for all `n-1` ranks. The cutoff can change the sign, and even a zero score
can hide complete loss of the nearest neighbors.

[Gap Index](docs/measures/gap-index.md) compares relative triangle areas
using the same row IDs in both spaces. The development version requires
distinct points in a two-dimensional projection and defaults to
`denominator_floor=0.0`. Use `make_spec("gi", denominator_floor=1e-6)`
for the earlier deformation denominator.

See [Migrating from 0.5.4](docs/guides/migration.md) for a comparison of
defaults and examples of earlier scoring conventions.

Read the [quickstart](https://hyeonword.com/zadu/getting-started/quickstart/),
[choose measures](https://hyeonword.com/zadu/guides/choosing-measures/), or
browse the complete [measure reference](https://hyeonword.com/zadu/measures/).

The [measure guides](docs/measures/index.md) cover formulas, parameters and
sources for all 22 measures. See the [verification results](docs/correctness/index.md)
or [run the checks](verification/README.md) from a source checkout.

## Contributing

To propose a distortion measure, provide its name, paper, and an optional
reference implementation through the
[metric proposal form](https://github.com/hj-n/zadu/issues/new?template=metric-proposal.yml).
See [CONTRIBUTING.md](CONTRIBUTING.md) for development and correctness
requirements.

<details>
<summary><strong>Citation</strong></summary>

Please cite both the original paper and the exact ZADU software version used in
your work.

### Original paper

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

Choose a release below and copy its BibTeX entry. Each software citation
retains the original ZADU authors and cumulatively adds major contributors
whose work is included in that or an earlier release.

<!-- zadu-citation-latest: 0.5.4 -->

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
