"""Distance Consistency with a temperature-scaled nearest-rival margin."""

from ._ivm_loss import centered_groups, label_groups
from ._pair_loss import _projection_unit
from .measures.utils.validation import validate_positive_real


def prepare_dsc(emb, label, temperature, runner=None):
    """Freeze the partition for one call, keeping the centroids trainable."""
    import torch

    tau = validate_positive_real(
        0.05 if temperature is None else temperature, "temperature"
    )
    limits = torch.finfo(emb.dtype)
    if not limits.tiny <= tau <= limits.max:
        raise ValueError(
            "temperature is outside the normal range of the embedding dtype"
        )
    return label_groups(emb, label, metric="DSC", runner=runner), tau


def dsc_loss(emb, partition, tau):
    """Mean soft failure. Differentiate through both centers and total scatter."""
    from ._class_cpu import class_loss

    unit = _projection_unit(emb, "DSC")
    return class_loss(
        emb, unit, partition, lambda y: _reference(y, partition, tau, unit), tau
    )


def _reference(emb, partition, tau, unit):
    import torch

    ids, counts, _ = partition
    residuals, base, means = centered_groups(emb, partition, unit)
    centers = base + means
    centers = centers - centers[0]
    grand = (centers * counts[:, None]).sum(dim=0) / len(ids)
    own = residuals.square().sum(dim=1)
    between = ((centers - grand).square() * counts[:, None]).sum()
    scale = (own.sum() + between) / len(ids)
    if not torch.isfinite(scale) or scale <= 0:
        raise FloatingPointError("DSC requires finite positive total scatter")

    # Exclude only the own center. amin shares derivatives across equally
    # close rivals, independently of the ordering of class labels.
    offsets = centers[ids, None] - centers[None, :]
    squared = (residuals[:, None] + offsets).square().sum(dim=2)
    rival = squared.scatter(1, ids[:, None], float("inf")).amin(dim=1)
    return torch.sigmoid(((own - rival) / scale) / tau).mean()
