"""Local Procrustes (Goldberg and Ritov, eq. 4), first-order envelope derivative."""

import numpy as np

from .measures.procrustes import _shift


def _compress(x, indices):
    """Cache A in an orthonormal basis for each original patch's row space."""
    n, k = indices.shape
    d = x.shape[1]
    units = np.empty((n, 1, 1))
    patches = np.empty((n, k, min(k, d)))
    batch = max(1, 1048576 // (k * d))
    for start in range(0, n, batch):
        rows = slice(start, start + batch)
        p = x[indices[rows]]
        with np.errstate(over="ignore"):
            a = _shift(p)
        peak = np.abs(a).max(axis=(1, 2), keepdims=True)
        if (peak == 0).any():
            raise ValueError(
                "Procrustes is undefined for an original-space neighborhood with zero variance"
            )
        # Common binary units keep both patch energies in the original ratio.
        # Overflow in a difference requires scaling before subtraction.
        overflow = ~np.isfinite(peak[:, 0, 0])
        unit = np.ldexp(1.0, np.frexp(peak)[1] - 1)
        if overflow.any():
            unit[overflow] = 2.0**1023
            a[overflow] = _shift(p[overflow] / unit[overflow])
            a[~overflow] /= unit[~overflow]
        else:
            a /= unit
        units[rows] = unit
        a -= a.mean(axis=1, keepdims=True)
        if d > k:
            # A.T = Q R. R.T preserves AA.T and every singular value of A.T B.
            a = np.linalg.qr(a.transpose(0, 2, 1), mode="r").transpose(0, 2, 1)
        patches[rows] = a
    return patches, units


def _target(runner, emb):
    import torch

    cached = getattr(runner, "_proc_target", None)
    if cached is not None and (cached[0].device, cached[0].dtype) == (
        emb.device,
        emb.dtype,
    ):
        return cached
    plan = runner._execution_plan.metric_plans[0]
    indices = runner._resource_cache.arguments_for(plan)["knn_info"]
    patches, units = _compress(runner.orig, indices)
    with torch.inference_mode(False), torch.no_grad():
        a = torch.as_tensor(patches, device=emb.device, dtype=emb.dtype)
        unit = torch.as_tensor(units, device=emb.device, dtype=emb.dtype)
        if not torch.isfinite(unit).all() or (unit == 0).any():
            raise ValueError("Original Procrustes scale requires a float64 embedding")
        ids = torch.tensor(indices, device=emb.device, dtype=torch.long)
        cached = a, unit, ids, a.square().sum(dim=(1, 2))
    runner._proc_target = cached
    return cached


def _fit(a, b, energy, gradient):
    import torch

    cross = a.transpose(1, 2) @ b
    if not torch.isfinite(cross).all():
        raise FloatingPointError("Procrustes cross-product exceeds the tensor range")
    # Keep the decomposition outside autograd, including at repeated values.
    if cross.device.type == "mps":
        u, s, vt = (
            v.to(cross.device)
            for v in torch.linalg.svd(cross.cpu(), full_matrices=False)
        )
    else:
        u, s, vt = torch.linalg.svd(cross, full_matrices=False)
    squared = b.square().sum(dim=(1, 2))
    error = (energy + squared) - 2 * s.sum(dim=1)
    # Near a perfect fit subtracting energies loses the residual. Evaluate
    # directly in the wider space, even when k < embedding width.
    close = error <= torch.finfo(b.dtype).eps ** 0.5 * (energy + squared)
    if close.any():
        x, y = a[close], b[close]
        if x.shape[2] < y.shape[2]:
            # U V.T has orthonormal rows here, so fit X into Y instead.
            residual = y - x @ (u[close] @ vt[close])
        else:
            residual = x - y @ (u[close] @ vt[close]).transpose(1, 2)
        error[close] = residual.square().sum(dim=(1, 2))
    value = (error / energy).mean()
    if not torch.isfinite(value):
        raise OverflowError("Procrustes score exceeds the tensor range")
    if not gradient:
        return value, None
    # The partial polar factor omits arbitrary null-space completions.
    tol = torch.finfo(b.dtype).eps * max(cross.shape[1:]) * s[:, :1]
    polar = (u * (s > tol).unsqueeze(1)) @ vt
    g = (b - a @ polar) * (2.0 / len(b) / energy[:, None, None])
    return value, g


def _check_gradient(grad):
    import torch

    if grad is not None and not torch.isfinite(grad).all():
        raise FloatingPointError("Procrustes gradient exceeds the tensor range")
    return grad


def proc_loss(runner, emb):
    import torch

    if emb.shape[1] > runner.orig.shape[1]:
        raise ValueError(
            "Procrustes requires embedding dimension <= original dimension"
        )
    if runner.orig.dtype.kind not in "biuf":
        raise TypeError("Procrustes requires real coordinates")
    a, unit, ids, energy = _target(runner, emb)
    p = emb[ids]
    if p.requires_grad and (unit < torch.finfo(emb.dtype).tiny).any():
        p.register_hook(_check_gradient)
    shifted = p - p[:, :1]
    if not torch.isfinite(shifted).all():
        shifted = torch.where(
            shifted.isinf(), p / unit - p[:, :1] / unit, shifted / unit
        )
    else:
        shifted = shifted / unit
    b = shifted - shifted.mean(dim=1, keepdim=True)
    with torch.no_grad():
        value, g = _fit(a, b, energy, b.requires_grad)
    if g is None:
        return value
    # Attach only the first derivative of the minimized objective. Autograd
    # centers it, rescales and sums contributions at shared neighbor IDs.
    return value + ((b - b.detach()) * g).sum()
