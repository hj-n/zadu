"""Pairwise Label Trustworthiness and Continuity (Jeon et al., 2024)."""

from enum import Enum
from itertools import combinations
from math import comb
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from .utils import label_cvms
from .utils.validation import validate_dsc_tie_method, validate_labels, validate_pair

CVMType = Literal["dsc", "ch_a"]


class _Default(Enum):
    OMITTED = "omitted"


_DEFAULT = _Default.OMITTED


def resolve_options(cvm, tie_method=_DEFAULT, dsc_scale=_DEFAULT):
    """Resolve conditional defaults identically for the direct and planned APIs."""
    if not isinstance(cvm, str):
        raise TypeError("cvm must be a string")
    cvm = cvm.lower()
    if cvm == "ch_btw":
        raise ValueError(
            'CH-btw was removed. Use cvm="ch_a" for the new CH-A formula '
            "or ZADU 0.5.4 to reproduce historical CH-btw results."
        )
    if cvm not in get_args(CVMType):
        raise ValueError('Invalid cvm. Choose "dsc" or "ch_a"')
    if cvm == "ch_a":
        if tie_method is not _DEFAULT or dsc_scale is not _DEFAULT:
            raise ValueError("tie_method and dsc_scale apply only to DSC")
        return {"cvm": cvm}
    if dsc_scale is _DEFAULT:
        dsc_scale = "accuracy"
    if not isinstance(dsc_scale, str):
        raise TypeError("dsc_scale must be a string")
    if dsc_scale not in ("accuracy", "author"):
        raise ValueError('dsc_scale must be "accuracy" or "author"')
    if tie_method is _DEFAULT:
        tie_method = "first_label" if dsc_scale == "author" else "strict"
    validate_dsc_tie_method(tie_method)
    if dsc_scale == "author" and tie_method != "first_label":
        raise ValueError('dsc_scale="author" requires tie_method="first_label"')
    return {"cvm": cvm, "tie_method": tie_method, "dsc_scale": dsc_scale}


def _pair_scores(orig, emb, labels, encoded, options):
    groups = np.split(
        np.argsort(encoded, kind="stable"), np.bincount(encoded).cumsum()[:-1]
    )
    for i, j in combinations(range(len(groups)), 2):
        rows = np.concatenate((groups[i], groups[j]))
        split = len(groups[i])
        if options["cvm"] == "dsc":
            membership = np.zeros(len(rows), dtype=np.intp)
            membership[split:] = 1
            args = membership, options["tie_method"], options["dsc_scale"]
            yield (
                label_cvms.pair_dsc(orig[rows], *args),
                label_cvms.pair_dsc(emb[rows], *args),
            )
        else:
            pair = []
            for name, points in (("original", orig), ("embedding", emb)):
                try:
                    pair.append(label_cvms.ch_a(points[rows], split))
                except ValueError as exc:
                    names = (labels[i], labels[j])
                    raise ValueError(
                        f"CH-A undefined in {name} space for labels {names!r}: {exc}"
                    ) from exc
            yield tuple(pair)


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    label: npt.NDArray,
    cvm: CVMType | str = "dsc",
    *,
    tie_method: str | _Default = _DEFAULT,
    dsc_scale: str | _Default = _DEFAULT,
) -> dict:
    """Compare every unordered class pair, giving each pair equal weight.

    DSC defaults to strict nearest-centroid success and the accuracy scale.
    Use tie_method="first_label" for sorted-label ties. dsc_scale="author"
    selects first_label and maps accuracy a to 2a-1, allowing negative scores.
    cvm="ch_a" selects deterministic binary CH-A and takes no DSC options.
    """
    options = resolve_options(cvm, tie_method, dsc_scale)
    orig, emb = validate_pair(orig, emb)
    label = validate_labels(label, len(orig), min_classes=2)
    if any(v.dtype.kind not in "biuf" for v in (orig, emb)):
        raise TypeError("Label T&C requires real coordinates")
    with np.errstate(over="ignore"):
        orig, emb = (v.astype(np.float64, copy=False) for v in (orig, emb))
    if not (np.isfinite(orig).all() and np.isfinite(emb).all()):
        raise ValueError("Label T&C requires finite float64 coordinates")
    labels, encoded = np.unique(label, return_inverse=True)
    total = comb(len(labels), 2)
    lost = gained = 0
    for original, projected in _pair_scores(
        orig, emb, labels.tolist(), encoded, options
    ):
        delta = original - projected
        lost += max(delta, 0)
        gained += max(-delta, 0)
    return {
        "label_trustworthiness": float(1 - lost / total),
        "label_continuity": float(1 - gained / total),
    }
