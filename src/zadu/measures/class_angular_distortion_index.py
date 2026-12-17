import numpy as np
import numpy.typing as npt

from ..kernels import cadi
from ..kernels.cadi import _get_cosine as _get_cosine
from .utils.validation import resolve_triplets, validate_labels, validate_pair


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    label: npt.NDArray,
    n_triplets: int = 0,
    random_seed: int | np.random.Generator | None = None,
    *,
    sampling: str = "uniform_triplets",
    scale: str = "unit",
) -> dict:
    """Measure angular distortion from an anchor outside the endpoint class.

    Sample eligible triples uniformly (40 per row by default), evaluate the
    full mean with sampling="exact", or use the 0.5.4 sampling and cosine
    conventions with sampling="legacy" (10 per row by default). A positive
    n_triplets overrides the draw count. Set random_seed for repeatability.
    Exact mode takes neither a positive draw count nor a seed.

    The default unit loss is the squared cosine change divided by four.
    scale="paper" reports the unscaled loss for uniform and exact modes.
    Lower is better on both scales.

    Gunaratne, Kobourov and Miller (2026), Class Angular Distortion Index
    for Dimensionality Reduction, section 3. doi:10.1111/cgf.70465
    """
    orig, emb = validate_pair(orig, emb, min_samples=3)
    label = validate_labels(label, len(orig), min_classes=2)
    count = resolve_triplets(len(orig), n_triplets, sampling, scale, random_seed)
    blocks = cadi.layout(label)
    x, y = np.asarray(orig, dtype=np.float64), np.asarray(emb, dtype=np.float64)
    if sampling == "exact":
        score = cadi.exact(x, y, blocks)
    else:
        rng = np.random.default_rng(random_seed)
        score = cadi.sampled(x, y, blocks, rng, count, sampling == "legacy")
    return {
        "class_angular_distortion_index": float(score * (4 if scale == "paper" else 1))
    }
