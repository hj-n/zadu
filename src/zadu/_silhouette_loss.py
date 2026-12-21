"""Differentiable fixed-label Silhouette (Rousseeuw, 1987, section 2)."""

from ._ivm_loss import groups


def _wide_distances(emb, ids, counts):
    """Choose row units when one scale would erase short neighborhoods."""
    import torch

    n, d = emb.shape
    with torch.no_grad():
        # Bound each class by its largest coordinate gap from the query.
        gaps = emb.new_zeros((n, n))
        for col in emb.unbind(1):
            gaps = torch.maximum(gaps, (col[:, None] - col[None, :]).abs())
        bounds = emb.new_zeros((n, len(counts)))
        bounds.scatter_reduce_(1, ids.expand(n, -1), gaps, "amax")
        own = bounds.gather(1, ids[:, None])
        bounds.scatter_(1, ids[:, None], torch.inf)
        scale = torch.maximum(own, bounds.amin(dim=1, keepdim=True))
        scale = torch.where(scale == 0, 1.0, scale).clamp_max(
            torch.finfo(emb.dtype).max
        )

    # Own distances and at least one rival class are bounded by 2√d
    # in these units, even if subtraction overflowed. A class with any
    # gap above 4n√d cannot minimize the mean, even after clipping.
    limit = 4 * n * d**0.5
    norm = emb.new_zeros((n, n))
    for col in emb.unbind(1):
        diff = col[:, None] - col[None, :]
        half = col * 0.5
        finite = torch.isfinite(diff)
        gap = torch.where(finite, diff, half[:, None] - half[None, :])
        gap = (gap / scale).clamp(-limit, limit) * torch.where(finite, 1.0, 2.0)
        zero = (norm == 0) & (gap == 0)
        norm = torch.hypot(torch.where(zero, 1.0, norm), gap)
        norm = torch.where(zero, 0.0, norm)
    return norm


def _distances(emb, unit, ids, counts):
    """Use direct differences and mask zero distances before taking roots."""
    import torch

    with torch.no_grad():
        # Leave room for cancellation in a difference before squaring.
        info = torch.finfo(emb.dtype)
        small = torch.where(emb != 0, emb.abs(), torch.inf).amin()
        return_wide = small < unit * (info.tiny**0.5 / info.eps)
    if return_wide:
        return _wide_distances(emb, ids, counts)
    points = emb / unit if unit >= 1 else emb
    squared = 0
    for col in points.unbind(1):
        diff = col[:, None] - col[None, :]
        squared = squared + (diff if unit >= 1 else diff / unit).square()
    positive = squared > 0
    return torch.where(positive, torch.where(positive, squared, 1.0).sqrt(), 0.0)


def silhouette_loss(emb, label, unit, runner=None):
    """One minus the mean score, including zero scores for singleton rows."""
    from ._class_cpu import class_loss

    partition = groups(emb, label, runner)
    return class_loss(emb, unit, partition, lambda y: _reference(y, partition, unit))


def _reference(emb, partition, unit):
    import torch

    ids, counts, _ = partition
    distances = _distances(emb, unit, ids, counts)
    sums = emb.new_zeros((len(emb), len(counts))).index_add_(1, ids, distances)
    own = ids[:, None]
    sizes = counts[ids]
    a = sums.gather(1, own).squeeze(1) / (sizes - 1).clamp_min(1)
    # amin shares gradients among all closest rival classes. A singleton
    # still participates in every other class's nearest-rival calculation.
    b = (sums / counts).scatter(1, own, torch.inf).amin(dim=1)
    denom = torch.maximum(a, b)
    valid = (sizes > 1) & (denom > 0)
    # Keep a == b > 0 active. The numerator is zero but its derivative isn't.
    score = torch.where(valid, b - a, 0.0) / torch.where(valid, denom, 1.0)
    return 1 - score.mean()
