"""Distance Consistency (Sips et al., 2009, section 4.1, Definition 4)."""

import numpy as np
import numpy.typing as npt

from zadu.kernels.dsc import centroid_hits

from .utils.validation import as_finite_2d, validate_dsc_tie_method, validate_labels


def measure(
    emb: npt.NDArray,
    label: npt.NDArray,
    *,
    tie_method: str = "strict",
) -> dict:
    """Fraction of rows whose nearest projected centroid is their own.

    Include each observation in its class mean. At least two classes are
    required. By default, a tie for nearest fails. With "first_label" the
    first tied class in sorted label order wins. Compare squared Euclidean
    distances using the coordinates after float64 conversion.
    """
    validate_dsc_tie_method(tie_method)
    points = as_finite_2d(emb, "emb")
    if points.dtype.kind not in "biuf":
        raise TypeError("DSC requires real coordinates")
    with np.errstate(over="ignore"):
        points = points.astype(np.float64, copy=False)
    if not np.isfinite(points).all():
        raise ValueError("DSC requires finite float64 coordinates")
    labels = validate_labels(label, len(points), min_classes=2)
    _, encoded = np.unique(labels, return_inverse=True)
    hits = centroid_hits(points, encoded, tie_method)
    return {"distance_consistency": int(hits.sum()) / len(hits)}
