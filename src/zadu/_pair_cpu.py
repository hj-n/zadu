"""Streaming CPU reductions for two-dimensional training coordinates.

Each worker owns a coordinate gradient. Interleaved rows balance a triangle
without building its indices. The reference graph remains available for
higher derivatives and inputs outside the safe arithmetic range.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from numba import njit


def eligible(emb):
    import torch

    return (
        emb.device.type == "cpu"
        and emb.shape[1] == 2
        and len(emb) >= 128
        and type(emb) in (torch.Tensor, torch.nn.Parameter)
        and not emb.is_neg()
        and not torch.compiler.is_compiling()
        # torch.func wraps ordinary Tensor objects without NumPy storage.
        # Fall back to the graph if the runtime cannot report transforms.
        and not getattr(torch._C, "_are_functorch_transforms_active", lambda: True)()
        and torch.autograd.forward_ad.unpack_dual(emb).tangent is None
    )


@lru_cache(maxsize=1)
def _executor(pid):
    # A forked child must never submit work to its parent's vanished threads.
    return ThreadPoolExecutor(max_workers=3, thread_name_prefix="zadu-loss")


def cpu_pool(workers):
    """Reuse at most three helper threads. The caller handles one block."""
    return _executor(os.getpid()) if workers > 1 else None


def _parallel(pool, fn, args, ranges):
    tasks = []
    try:
        for bounds in ranges[:-1]:
            tasks.append(pool.submit(fn, *args, *bounds))
        last = fn(*args, *ranges[-1])
        return [task.result() for task in tasks] + [last]
    except BaseException:
        # Even on failure no worker may retain access to caller buffers.
        from concurrent.futures import wait

        wait(tasks)
        raise


def blocks(kernel, points, *args):
    import torch

    n = len(points)
    count = 1 if n < 512 else min(torch.get_num_threads(), 4)
    if count == 1:
        return [kernel(points, *args, 0, 1)]
    ranges = [(i, count) for i in range(count)]
    return _parallel(cpu_pool(count), kernel, (points, *args), ranges)


@lru_cache(maxsize=1)
def _streaming_op():
    import torch

    class Streaming(torch.autograd.Function):
        @staticmethod
        def forward(ctx, points, value, pullback, reference):
            ctx.save_for_backward(points)
            ctx.pullback = pullback
            ctx.reference = reference
            return value

        @staticmethod
        def backward(ctx, upstream):
            (points,) = ctx.saved_tensors
            if torch.is_grad_enabled():
                # Rebuild from the original tensor so fitted scales, softmax
                # normalizers and diameter ties participate in the Hessian.
                (grad,) = torch.autograd.grad(
                    ctx.reference(points), points, upstream, create_graph=True
                )
            elif callable(ctx.pullback):
                grad = ctx.pullback(points.detach(), upstream)
            else:
                grad = ctx.pullback * upstream
            return grad, None, None, None

    return Streaming


def attach(emb, value, pullback, reference):
    import torch

    if not torch.is_grad_enabled() or not emb.requires_grad:
        return value
    return _streaming_op().apply(emb, value, pullback, reference)


@njit(cache=True, nogil=True)
def planar_peak(y):
    """Largest absolute coordinate among varying columns only."""
    x0 = x1 = y[0, 0]
    z0 = z1 = y[0, 1]
    for i in range(1, len(y)):
        x0 = min(x0, y[i, 0])
        x1 = max(x1, y[i, 0])
        z0 = min(z0, y[i, 1])
        z1 = max(z1, y[i, 1])
    return max(
        max(abs(x0), abs(x1)) if x0 != x1 else 0.0,
        max(abs(z0), abs(z1)) if z0 != z1 else 0.0,
    )


def scaled(emb, unit):
    """Use binary units only where squared lengths and their ratios are safe."""
    if not eligible(emb) or not 1e-70 <= unit <= 1e70:
        return None
    points = emb.detach().contiguous().numpy()
    peak = np.max(np.abs(points))
    if not 1e-30 <= float(peak) / unit <= 1e30:
        return None
    return points / unit if unit != 1 else points


@njit(cache=True, nogil=True)
def _moments(y, u, start, step):
    n = len(y)
    total = energy = dot = 0.0
    for i in range(start, n - 1, step):
        pos = i * (2 * n - i - 1) // 2
        for j in range(i + 1, n):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            v = math.sqrt(dx * dx + dy * dy)
            total += v
            energy += v * v
            dot += v * u[pos]
            pos += 1
    return total, energy, dot


@njit(cache=True, nogil=True)
def _residual(y, u, norm, fit, mean, corr, offset, start, step):
    n = len(y)
    grad = np.zeros_like(y)
    loss = 0.0
    for i in range(start, n - 1, step):
        pos = i * (2 * n - i - 1) // 2
        gx = gy = 0.0
        for j in range(i + 1, n):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            v = math.sqrt(dx * dx + dy * dy)
            projected = (v - mean) * fit
            residual = projected - u[pos] / norm
            loss += residual * residual
            if v > 0:
                # The fitted stress residual is orthogonal to v. Pearson
                # projects out the component along the centered direction.
                weight = (residual + corr * projected + offset) * fit / v
                gx += weight * dx
                gy += weight * dy
                grad[j, 0] -= weight * dx
                grad[j, 1] -= weight * dy
            pos += 1
        grad[i, 0] += gx
        grad[i, 1] += gy
    return loss, grad


def distance_loss(emb, target, metric, unit, reference):
    import torch

    points = scaled(emb, unit)
    if points is None:
        return reference(emb)
    y = points.astype(np.float64, copy=False)
    if np.any((np.abs(y) < 1e-100) & (y != 0)):
        return reference(emb)
    u = target.lengths.numpy()
    norm = target.original_norm.item()
    pearson = metric == "pr"
    mean = corr = 0.0
    fit = 1 / norm
    if metric != "stress":
        total, energy, dot = np.sum(blocks(_moments, y, u), axis=0)
        if pearson:
            mean = total / len(u)
            scatter = energy - mean * total
            if scatter <= 1e-5 * energy:
                return reference(emb)
            fit = 1 / math.sqrt(scatter)
            corr = (dot - total * target.mean) * fit / norm - 1
        else:
            if energy <= 0 or dot <= 0:
                return reference(emb)
            fit *= dot / energy
    elif (y == y[0]).all():
        return reference(emb)
    parts = blocks(_residual, y, u, norm, fit, mean, corr, target.mean / norm)
    loss = sum(a for a, _ in parts) * (0.5 if pearson else 1)
    if not torch.finfo(emb.dtype).eps * 32 < loss < torch.finfo(emb.dtype).max:
        return reference(emb)
    grad = sum(g for _, g in parts) * ((1 if pearson else 2) / unit)
    return attach(
        emb, emb.new_tensor(loss), torch.from_numpy(grad).to(emb.dtype), reference
    )


@njit(cache=True, nogil=True)
def _student(y, p, log_p, start, step):
    """Keep attractive and repulsive terms separate until Z is known."""
    n = len(y)
    attraction = np.zeros_like(y)
    repulsion = np.zeros_like(y)
    loss = mass = normalizer = 0.0
    for i in range(start, n - 1, step):
        pos = i * (2 * n - i - 1) // 2
        row_loss = row_mass = row_sum = 0.0
        for j in range(i + 1, n):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            denom = 1 + dx * dx + dy * dy
            w = 1 / denom
            a = p[pos] * w
            r = w * w
            row_sum += w
            row_mass += p[pos]
            row_loss += p[pos] * (log_p[pos] + math.log(denom))
            attraction[i, 0] += a * dx
            attraction[i, 1] += a * dy
            attraction[j, 0] -= a * dx
            attraction[j, 1] -= a * dy
            repulsion[i, 0] += r * dx
            repulsion[i, 1] += r * dy
            repulsion[j, 0] -= r * dx
            repulsion[j, 1] -= r * dy
            pos += 1
        loss += row_loss
        mass += row_mass
        normalizer += row_sum
    return loss, mass, normalizer, attraction, repulsion


@njit(cache=True, nogil=True)
def _gaussian(y, p, log_p, start, step):
    """Directed SNE. Center logits at each row's nearest non-self neighbor."""
    n = len(y)
    grad = np.zeros_like(y)
    row = np.empty(n)
    loss = 0.0
    for i in range(start, n, step):
        minimum = math.inf
        for j in range(n):
            dx = y[i, 0] - y[j, 0]
            dy = y[i, 1] - y[j, 1]
            row[j] = dx * dx + dy * dy
            if i != j:
                minimum = min(minimum, row[j])
        row_loss = mass = normalizer = 0.0
        for j in range(n):
            if i != j:
                gap = row[j] - minimum
                row_loss += p[i, j] * (log_p[i, j] + gap)
                mass += p[i, j]
                row[j] = math.exp(-gap)
                normalizer += row[j]
        loss += row_loss + mass * math.log(normalizer)
        for j in range(n):
            if i != j:
                weight = 2 * (p[i, j] - mass * row[j] / normalizer)
                for k in range(2):
                    change = weight * (y[i, k] - y[j, k])
                    grad[i, k] += change
                    grad[j, k] -= change
    return loss, grad


def divergence(emb, p, log_p, reference):
    import torch

    points = scaled(emb, 1)
    if points is None or np.abs(points).max() > 1e15:
        return reference(emb)
    y = points.astype(np.float64, copy=False)
    threshold = math.sqrt(torch.finfo(emb.dtype).eps)
    if p.ndim == 1:
        parts = blocks(_student, y, p.numpy(), log_p.numpy())
        loss, mass, z = np.sum([a[:3] for a in parts], axis=0)
        loss += mass * math.log(z)
        grad = 2 * sum(a - (mass / z) * r for _, _, _, a, r in parts)
    else:
        threshold *= len(y)
        parts = blocks(_gaussian, y, p.numpy(), log_p.numpy())
        loss = sum(a for a, _ in parts)
        grad = sum(g for _, g in parts)
    if loss <= threshold:
        return reference(emb)
    return attach(
        emb, emb.new_tensor(loss), torch.from_numpy(grad).to(emb.dtype), reference
    )


def row_blocks(pool, workers, n, fn, *args):
    """Partition a contiguous range and collect worker results in order."""
    if pool is None:
        return [fn(*args, 0, n)]
    ranges = [(i * n // workers, (i + 1) * n // workers) for i in range(workers)]
    return _parallel(pool, fn, args, ranges)
