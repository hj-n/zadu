"""Empirical Chazal profiles with a piecewise differentiable mass cutoff."""

from ._density_loss import profile_l1
from .engine.resources import CHAZAL_PROFILES
from .kernels.dtm import _cut


def _original_profile(runner, emb):
    import torch

    cached = getattr(runner, "_chazal_target", None)
    if cached is not None and (cached.device, cached.dtype) == (emb.device, emb.dtype):
        return cached
    bindings = runner._execution_plan.metric_plans[0].bindings
    request = next(b.requests[0] for b in bindings if b.requirement == CHAZAL_PROFILES)
    values = runner._resource_cache.get(request).normalized()
    with torch.inference_mode(False), torch.no_grad():
        target = torch.tensor(values, dtype=emb.dtype, device=emb.device)
    runner._chazal_target = target
    return target


def _weights(distances, k, part):
    """Freeze only membership. Split remaining mass across the entire tie."""
    import torch

    with torch.no_grad():
        # Include self. At an integral cutoff use the last included value.
        width = k + int(part > 0)
        if distances.device.type == "mps":
            boundary = distances.sort(dim=1).values[:, width - 1 : width]
        else:
            boundary = distances.kthvalue(width, dim=1, keepdim=True).values
        inside = distances < boundary
        tied = distances == boundary
        remaining = (k - inside.sum(dim=1, keepdim=True)).to(distances.dtype) + part
        share = remaining / tied.sum(dim=1, keepdim=True)
        return torch.where(tied, share, inside)


def _tiny_radii(points, unit, rows, k, part, total):
    """Rescale short neighborhoods before squaring when a global unit loses them."""
    import torch

    def differences():
        for col in points.unbind(1):
            delta = col[rows, None] - col[None, :]
            yield delta if unit >= 1 else delta / unit

    with torch.no_grad():
        distances = torch.zeros_like(points[rows, :1]).expand(-1, len(points))
        for delta in differences():
            distances = torch.hypot(distances, delta)
        weights = _weights(distances, k, part)
        selected = weights > 0
        scale = torch.where(selected, distances, 0.0).amax(dim=1, keepdim=True)
        scale = torch.where(scale > 0, scale, 1.0)
    # Exclude distant points before dividing by the tiny neighborhood scale.
    squared = sum(
        (torch.where(selected, d, 0.0) / scale).square() for d in differences()
    )
    return scale[:, 0] * _rms(squared, weights, total)


def _rms(squared, weights, total):
    import torch

    energy = (weights * squared).sum(dim=1) / total
    # Mask before sqrt so a zero-radius neighborhood has zero derivative.
    positive = energy > 0
    return torch.where(positive, torch.where(positive, energy, 1.0).sqrt(), 0.0)


def chazal_loss(runner, emb, unit):
    """Mean absolute error of diameter-normalized RMS distance profiles."""
    from ._profile_cpu import profile

    p = _original_profile(runner, emb)
    cuts = _cut(len(emb), runner._metrics[0].params["mass"])
    q = profile(emb, unit, lambda points: _torch_profile(points, unit, cuts), cuts=cuts)
    return profile_l1(runner, emb, p, q, CHAZAL_PROFILES)


def _torch_profile(emb, unit, cuts):
    import torch

    k, part, total = cuts
    points = emb / unit if unit >= 1 else emb
    squared = 0
    for col in points.unbind(1):
        delta = col[:, None] - col[None, :]
        squared = squared + (delta if unit >= 1 else delta / unit).square()
    weights = _weights(squared, k, part)
    radius = _rms(squared, weights, total)
    tiny = radius < torch.finfo(emb.dtype).tiny ** 0.5
    if tiny.any():
        radius = radius.clone()
        radius[tiny] = _tiny_radii(points, unit, tiny, k, part, total)
    return radius / squared.amax().sqrt()
