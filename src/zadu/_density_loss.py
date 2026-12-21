"""Differentiable TopoAE density shares, Moor et al. (2020), section 5.1.3."""

import math

from .engine.resources import DENSITIES


def _original_density(runner, emb):
    import torch

    cached = getattr(runner, "_density_target", None)
    if cached is not None and (cached.device, cached.dtype) == (emb.device, emb.dtype):
        return cached
    bindings = runner._execution_plan.metric_plans[0].bindings
    request = next(b.requests[0] for b in bindings if b.requirement == DENSITIES)
    values = runner._resource_cache.get(request)
    with torch.inference_mode(False), torch.no_grad():
        target = torch.tensor(values, dtype=emb.dtype, device=emb.device)
    runner._density_target = target
    return target


def density_pair(runner, emb, unit):
    """Reuse fixed input shares and differentiate the full projected kernel."""
    from ._profile_cpu import profile

    p = _original_density(runner, emb)
    sigma = runner._metrics[0].params["sigma"]
    rows = profile(
        emb, unit, lambda points: _torch_rows(points, unit, sigma), sigma=sigma
    )
    return p, rows / rows.sum()


def _torch_rows(emb, unit, sigma):
    import torch

    # The binary unit cancels out. Scale down before subtraction to avoid
    # overflow, and scale up afterwards to tolerate large constant columns.
    points = emb / unit if unit >= 1 else emb

    def differences():
        for col in points.unbind(1):
            delta = col[:, None] - col[None, :]
            yield delta if unit >= 1 else delta / unit

    squared = sum(delta.square() for delta in differences())
    # Keep the diameter in the graph. amax splits a tie over all maxima.
    diameter2 = squared.amax()
    if sigma < math.sqrt(torch.finfo(emb.dtype).tiny):
        # Scaling lengths before squaring preserves close pairs even at
        # subnormal bandwidths. A self-pair always has unit weight.
        width = math.sqrt(sigma)
        if width < torch.finfo(emb.dtype).tiny:
            raise ValueError("This density bandwidth requires a float64 embedding")
        diameter = diameter2.sqrt()
        energy = sum(((delta / diameter) / width).square() for delta in differences())
    else:
        energy = (squared / diameter2) / sigma
    return torch.exp(-energy).sum(dim=1)


def density_kl(runner, emb, unit):
    import torch

    p, q = density_pair(runner, emb, unit)
    # Sum p log(p/q) - p + q. A local series keeps the loss and both
    # derivatives well conditioned near equality, including at p == q.
    # Only revisit the full profile if the distributions agree to roundoff.
    # An ulp in the row sums can otherwise move an exact KL minimum.
    residual = _profile_residual(runner, emb, p, q, DENSITIES, whole=True)
    t = -residual / q
    # In float32 a wider series region avoids subtracting two rounded
    # logarithms of similar, small masses. The omitted term is O(t^7).
    cutoff = 0.02 if p.dtype == torch.float32 else 0.001
    x = t.clamp(-cutoff, cutoff)
    series = x.square() * (0.5 + x * (-1 / 6 + x * (1 / 12 + x * (-1 / 20 + x / 30))))
    terms = torch.where(t.abs() < cutoff, q * series, p * (p.log() - q.log()) + (q - p))
    loss = terms.sum()
    if not torch.isfinite(loss):
        raise ValueError("Density KL exceeds the finite range")
    return loss


def density_l1(runner, emb, unit):
    """TopoAE density_global, with zero subgradient at equal shares."""
    p, q = density_pair(runner, emb, unit)
    return profile_l1(runner, emb, p, q, DENSITIES)


def _profile_residual(runner, emb, p, q, requirement, *, whole=False):
    """Refine q - p using the evaluation provider, retaining its derivatives."""
    import torch

    residual = q - p
    # A one-ulp reduction difference can change an L1 derivative by one.
    # Near a kink, resolve the residual with the evaluation provider. The
    # threshold selects a calculation, never a dead zone for small errors.
    with torch.no_grad():
        near = (p + q > 0) & (
            residual.abs() <= 8 * torch.finfo(emb.dtype).eps * (p + q)
        )
        refine = near.all() if whole else near.any()
        if refine:
            cache = runner._resource_cache
            check = cache.fork_original(cache.provider.fork())
            check.prepare_embedded(emb.detach().cpu().numpy())
            plan = runner._execution_plan.metric_plans[0]
            a, b = check.arguments_for(plan)[requirement.argument]
            if requirement != DENSITIES:
                a, b = a.normalized(), b.normalized()
            precise = emb.new_tensor(b - a)
            anchor = residual.clone()
    if refine:
        # Keep the projected density Jacobian and its higher derivatives.
        residual = torch.where(near, precise + (residual - anchor), residual)
    return residual


def profile_l1(runner, emb, p, q, requirement):
    """Resolve L1 kinks consistently with the corresponding measure."""
    import torch

    residual = _profile_residual(runner, emb, p, q, requirement)
    loss = residual.abs().sum() if requirement == DENSITIES else residual.abs().mean()
    if not torch.isfinite(loss):
        raise ValueError("DTM exceeds the finite range")
    return loss
