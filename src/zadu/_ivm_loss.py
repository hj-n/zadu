"""Fixed-label groups and differentiable Caliński-Harabasz scatter."""

import numpy as np

from .measures.utils.validation import validate_labels


def label_groups(emb, label, *, metric):
    import torch

    if label is None:
        raise ValueError(f"label is required for {metric}")
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    labels = validate_labels(label, len(emb), min_classes=2)
    _, first, ids, counts = np.unique(
        labels, return_index=True, return_inverse=True, return_counts=True
    )
    return (
        torch.as_tensor(ids.reshape(-1), dtype=torch.long, device=emb.device),
        torch.as_tensor(counts, dtype=emb.dtype, device=emb.device),
        torch.as_tensor(first, dtype=torch.long, device=emb.device),
    )


def groups(emb, label):
    partition = label_groups(emb, label, metric="IVM")
    if len(partition[1]) == len(emb):
        raise ValueError("IVM requires fewer classes than observations")
    return partition


def centered_groups(emb, partition, unit):
    """Compute member residuals and class centers in common binary units."""
    ids, counts, first = partition
    points = emb / unit if unit >= 1 else emb
    anchors = points[first]
    # Subtract a member of each class before summing. Identical members
    # then have exactly zero residual even near large, rounded centroids.
    offsets = points - anchors[ids]
    base = anchors - anchors[0]
    if unit < 1:
        offsets = offsets / unit
        base = base / unit
    sums = emb.new_zeros(anchors.shape).index_add_(0, ids, offsets)
    means = sums / counts[:, None]
    return offsets - means[ids], base, means


def ch_loss(emb, partition, *, report=False):
    """Minimize W / (W + B) and optionally report the untransformed CH."""
    import torch

    from ._pair_loss import _projection_unit

    ids, counts, first = partition
    residuals, base, means = centered_groups(
        emb, partition, _projection_unit(emb, "CH")
    )
    within = residuals.square().sum()
    if not within:
        if torch.equal(emb, emb[first[ids]]):
            raise ValueError("CH requires positive within-class scatter")
        raise FloatingPointError("CH within-class scatter underflowed in this dtype")

    centers = base + means
    centers = centers - centers[0]
    grand = (centers * counts[:, None]).sum(dim=0) / len(ids)
    between = ((centers - grand).square() * counts[:, None]).sum()
    loss = within / (within + between)
    if not torch.isfinite(loss) or not loss:
        raise FloatingPointError("CH loss is outside the positive finite range")
    score = None
    if report:
        # Keep small between-class scatters even when the loss rounds to 1.
        k = len(counts)
        score = (between.item() / within.item()) * ((len(ids) - k) / (k - 1))
        if not np.isfinite(score):
            raise OverflowError("CH score exceeds float64 range")
    return loss, score
