"""Piecewise and relaxed Gap Index objectives for projected coordinates.

The soft objective adapts the inclusion-score idea from Rakotosaona et al.,
Differentiable Surface Triangulation (2021), doi:10.1145/3478513.3480554.
Here the sigmoid uses normalized empty-circle clearance on a one-flip set.
"""

from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from .kernels.gap import triangulate
from .measures.gap_index import _area_shares, _area_squares, _score, _validate_inputs
from .measures.utils.validation import validate_positive_real


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _alternatives(points, faces):
    """Emit the two other faces of each convex adjacent pair, once each."""
    edges = np.concatenate(
        [faces[:, order] for order in ((0, 1, 2), (0, 2, 1), (1, 2, 0))]
    )
    edges = edges[np.lexsort(edges[:, :2].T[::-1])]
    shared = np.flatnonzero((edges[:-1, :2] == edges[1:, :2]).all(axis=1))
    i, j, k = edges[shared].T
    opposite = edges[shared + 1, 2]
    base = points[opposite] - points[k]
    left = _cross(base, points[i] - points[k])
    right = _cross(base, points[j] - points[k])
    convex = ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))
    pairs = np.concatenate([np.column_stack((k, opposite, t))[convex] for t in (i, j)])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def _inclusion(y, triangles, u, v, determinant, temperature):
    """Nearest nonvertex to each circumcenter decides empty-circle clearance."""
    import torch

    # Work in local RMS edge units so temperature survives rescaling.
    length = ((u.square() + v.square() + (u - v).square()).sum(1) / 3).sqrt()
    scale = length[:, None]
    u, v = u / scale, v / scale
    a = y[triangles[:, 0]]
    w = u.square().sum(1, keepdim=True) * v - v.square().sum(1, keepdim=True) * u
    # Keep the center multiplied by twice the signed determinant for the
    # gradient. Only the detached nearest-neighbor query needs its quotient.
    num = torch.stack((w[:, 1], -w[:, 0]), dim=1)
    den = 2 * determinant / length.square()
    center = a.detach() + (scale.detach() / den.detach()[:, None]) * num.detach()
    if not torch.isfinite(center).all():
        raise FloatingPointError("GI circumcenter outside float64 range")
    # At most three of the four closest points belong to the triangle.
    _, ids = cKDTree(y.detach().numpy()).query(center.numpy(), k=4)
    if (ids >= len(y)).any():
        raise FloatingPointError("GI circumcenter query outside float64 range")
    other = (ids[:, :, None] != triangles[:, None, :]).all(axis=2)
    blocker = ids[np.arange(len(ids)), other.argmax(axis=1)]
    offset = (y[blocker] - a) / scale
    # Rationalize |offset-center| - |center| to avoid subtracting large radii.
    top = den * offset.square().sum(1) - 2 * (offset * num).sum(1)
    bottom = (den[:, None] * offset - num).norm(dim=1) + num.norm(dim=1)
    clearance = den.sign() * top / bottom
    return torch.sigmoid(clearance / temperature)


def _weighted_score(p, q, floor):
    import torch

    diff = (p - q).abs()
    if floor == 0:
        total = diff.sum()
        return total / (1 + 0.5 * total)
    weights = torch.maximum(p, q)
    return (diff * (weights / weights.clamp_min(floor))).sum() / weights.sum()


class _AreaCache(NamedTuple):
    triangles: np.ndarray
    n_faces: int
    areas: list
    hard: np.ndarray
    soft: np.ndarray


class GapObjective:
    """Retain one mesh and its fixed input areas. Never retain a torch graph."""

    def __init__(self, runner, objective, temperature):
        self.x = runner.orig
        params = runner._metrics[0].params
        self.metric = params["metric"]
        self.floor = params["denominator_floor"]
        self.runner = runner
        self.soft = objective == "soft"
        self.tau = validate_positive_real(
            0.05 if temperature is None else temperature, "temperature"
        )
        if self.tau < np.finfo(float).tiny:
            raise ValueError("temperature is too small for float64")

    def _original(self, faces, n_faces, cached):
        if (
            cached is not None
            and n_faces == cached.n_faces
            and np.array_equal(faces, cached.triangles)
        ):
            return cached.hard, cached.soft
        if cached is None:
            areas = _area_squares(self.x, faces, self.metric)
        else:
            saved = dict(
                zip(map(tuple, cached.triangles.tolist()), cached.areas, strict=True)
            )
            keys = list(map(tuple, faces.tolist()))
            missing = [i for i, key in enumerate(keys) if key not in saved]
            if missing:
                values = _area_squares(self.x, faces[missing], self.metric)
                saved.update((keys[i], v) for i, v in zip(missing, values, strict=True))
            areas = [saved[key] for key in keys]
        hard = _area_shares(areas[:n_faces])
        soft = _area_shares(areas) if len(faces) > n_faces else hard
        if not callable(self.metric):
            self.runner._gi_target = _AreaCache(faces, n_faces, areas, hard, soft)
        return hard, soft

    def __call__(self, emb):
        import torch

        # Triangulate the original stored coordinates, including exact ties.
        raw = emb.cpu().double()
        _, points = _validate_inputs(self.x, raw.detach().numpy(), self.metric)
        cached = getattr(self.runner, "_gi_target", None)
        previous = None if cached is None else cached.triangles[: cached.n_faces]
        faces, q_exact = triangulate(points, previous=previous)
        # A binary rescaling preserves coordinate differences even at large offsets.
        exponent = int(np.frexp(np.max(np.abs(points)))[1])
        y = raw / (2.0 ** (exponent - 1))
        if self.soft and len(points) > 3:
            extra = _alternatives(y.detach().numpy(), faces)
            triangles = np.concatenate((faces, extra))
        else:
            triangles = faces
        p_exact, original = self._original(triangles, len(faces), cached)
        hard, _ = _score(p_exact, q_exact, self.floor)
        a, b, c = y[triangles].unbind(1)
        u, v = b - a, c - a
        det = _cross(u, v)
        if (det == 0).any():
            raise FloatingPointError(
                "GI triangle is too thin for float64 differentiation"
            )
        if self.soft and len(points) > 3:
            inclusion = _inclusion(y, triangles, u, v, det, self.tau)
            p = torch.from_numpy(original) * inclusion
            projected = det.abs()
            if hard == 0:
                # A perfect hard score need not imply matching flipped faces.
                # Certify all shares before taking the zero subgradient at
                # congruence, where roundoff in abs() can move a perfect start.
                exact = _area_shares(_area_squares(points, triangles, "euclidean"))
                relative = projected / projected.sum()
                projected = torch.from_numpy(exact) + (relative - relative.detach())
            q = projected * inclusion
            loss = _weighted_score(p / p.sum(), q / q.sum(), self.floor)
        else:
            # Use the certified shares for signs and ties, differentiating
            # through the determinants and the full area normalization.
            q = det.abs() / det.abs().sum()
            q = torch.from_numpy(q_exact) + (q - q.detach())
            loss = _weighted_score(torch.from_numpy(p_exact), q, self.floor)
            loss = hard + (loss - loss.detach())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite GI loss")
        return loss.to(dtype=emb.dtype).to(emb.device), hard


def optimize_gap(runner, y, direction, temperature, steps, lr, return_history):
    """Select the earliest best *exact* GI, including the initial layout."""
    import torch

    objective = GapObjective(runner, direction, temperature)
    adam = torch.optim.Adam([y], lr=lr)
    history = {"loss": [], "gap_index": []}
    best = float("inf")
    for step in range(steps + 1):
        adam.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < steps):
            loss, score = objective(y)
        if return_history:
            history["loss"].append(loss.item())
            history["gap_index"].append(score)
        if score < best:
            best = score
            result = y.detach().numpy().copy()
        if step < steps:
            loss.backward()
            if not torch.isfinite(y.grad).all():
                raise FloatingPointError(f"Nonfinite GI gradient at step {step+1}")
            adam.step()
    return (result, history) if return_history else result
