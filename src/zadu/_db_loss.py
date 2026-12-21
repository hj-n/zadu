"""Fixed-label Davies-Bouldin loss with independent p and q exponents."""

from fractions import Fraction

from ._ivm_loss import centered_groups
from ._pair_loss import _projection_unit


def _refine(emb, ids, unit, residuals, gaps, rows, pairs):
    """Recover near-zero differences from exact sums, retaining their Jacobians."""
    import torch

    with torch.no_grad():
        values = emb.detach().cpu().tolist()
        labels = ids.cpu().tolist()
        groups = [[] for _ in range(len(gaps))]
        for i, label in enumerate(labels):
            groups[label].append(i)
        centers = {}
        for label, members in enumerate(groups):
            centers[label] = [
                sum(Fraction(values[i][j]) for i in members) / len(members)
                for j in range(emb.shape[1])
            ]

        def difference(a, b):
            return [float((x - y) / Fraction(unit)) for x, y in zip(a, b, strict=True)]

        offsets = residuals.clone()
        distances = gaps.clone()
        for i in rows.nonzero().flatten().tolist():
            offsets[i] = emb.new_tensor(
                difference(map(Fraction, values[i]), centers[labels[i]])
            )
        for i, j in pairs.nonzero().tolist():
            distances[i, j] = emb.new_tensor(difference(centers[i], centers[j]))
    return offsets + (residuals - residuals.detach()), distances + (
        gaps - gaps.detach()
    )


def _norm(vectors, p):
    """Scale before taking powers, selecting zero derivative at the origin."""
    import torch

    if p == 1:
        return vectors.abs().sum(dim=-1)
    if p > torch.finfo(vectors.dtype).max ** 0.5:
        # Even the tie factor d**(1/p) rounds to one in this range.
        return vectors.abs().amax(dim=-1)
    scale = vectors.detach().abs().amax(dim=-1)
    nonzero = scale > 0
    safe = torch.where(nonzero, scale, 1.0)
    x = vectors / safe[..., None]
    # Exclude zero vectors (including the diagonal) before fractional
    # powers. A masked 0**p can still give NaN in the second derivative.
    if p == 2:
        power = x.square().sum(dim=-1)
    else:
        power = torch.where(nonzero[..., None], x.abs(), 1.0).pow(p).sum(dim=-1)
    return scale * torch.where(nonzero, power, 1.0).pow(1 / p)


def _scatter(radii, ids, counts, q):
    """Compute one power mean per class without evaluating 0**negative."""
    import torch

    def mean(values):
        return torch.zeros_like(counts).index_add_(0, ids, values) / counts

    if q == 1:
        return mean(radii)
    if q > torch.finfo(radii.dtype).max ** 0.5:
        return torch.zeros_like(counts).scatter_reduce_(
            0, ids, radii, "amax", include_self=False
        )
    scale = torch.zeros_like(counts).scatter_reduce_(0, ids, radii.detach(), "amax")
    active = scale > 0
    if q < 1 and ((radii == 0) & active[ids]).any():
        raise ValueError(
            "DB gradient is singular for q < 1 at the centroid of a noncollapsed class"
        )
    safe = torch.where(active, scale, 1.0)
    if q < 1:
        # Keep small exponents accurate near the geometric mean.
        logs = torch.where(active[ids], radii, 1.0).log() - safe[ids].log()
        if q < torch.finfo(radii.dtype).tiny:
            return scale * mean(logs).exp()
        return scale * (mean((logs * q).expm1()).log1p() / q).exp()
    x = torch.where(active[ids], radii / safe[ids], 1.0)
    return scale * mean(x.pow(q)).pow(1 / q)


def db_loss(emb, partition, params):
    """Average each class's largest scatter-to-separation ratio."""
    import torch

    ids, counts, _ = partition
    p, q = params["p"], params["q"]
    unit = _projection_unit(emb, "DB", allow_collapsed=True)
    residuals, base, means = centered_groups(emb, partition, unit)
    gaps = (base[:, None] - base[None, :]) + (means[:, None] - means[None, :])
    diagonal = torch.eye(len(counts), device=emb.device, dtype=torch.bool)
    with torch.no_grad():
        # The threshold triggers exact recomputation, never a distance floor.
        tol = 16 * torch.finfo(emb.dtype).eps * counts.max()
        near = gaps.abs().amin(-1) if p == 1 else gaps.abs().amax(-1)
        pairs = (near <= tol) & ~diagonal
        rows = (counts[ids] > 1) & (residuals.abs().amax(-1) <= tol)
    if pairs.any() or rows.any():
        residuals, gaps = _refine(emb, ids, unit, residuals, gaps, rows, pairs)
    separation = _norm(gaps, p)
    if ((separation == 0) & ~diagonal).any():
        raise ValueError("DB is undefined for coincident class centroids")
    scatter = _scatter(_norm(residuals, 2), ids, counts, q)
    numerator = scatter[:, None] + scatter[None, :]
    # Two collapsed classes have a zero ratio and zero selected gradient,
    # even if the reciprocal of their positive separation would overflow.
    ratio = numerator / separation.masked_fill(diagonal | (numerator == 0), 1.0)
    # amax splits a tie among all worst rivals. Each class gets one vote.
    score = ratio.masked_fill(diagonal, -torch.inf).amax(dim=1).mean()
    if not torch.isfinite(score):
        raise FloatingPointError("DB loss exceeds the finite range of the embedding")
    return score
