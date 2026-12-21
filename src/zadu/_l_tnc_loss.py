"""Label T&C over matched soft DSC scores or binary CH-A scores."""

from functools import partial

import numpy as np

from ._ivm_loss import centered_groups
from ._pair_loss import _projection_unit
from ._training_labels import partition as label_partition
from .measures.utils import label_cvms
from .measures.utils.validation import validate_positive_real

_DIRECTIONS = ("trustworthiness", "continuity", "mean")


def _ch_a(between, variance, radius, points, ids, names, pairs, space):
    """Use a bounded exponent and check numerically ambiguous spreads."""
    import torch

    # A common squared radius makes CH-A undefined. Check near-zero
    # spreads against the same integer arithmetic used by measure().
    small = variance.detach() <= (1e-12 * radius.detach()).square()
    fixed = torch.zeros_like(variance)
    if small.any():
        for i in small.nonzero().flatten().tolist():
            a, b = pairs[:, i].tolist()
            left, right = points[ids == a], points[ids == b]
            rows = torch.cat((left, right)).detach().numpy()
            try:
                ratio = label_cvms._exact_ratio(rows, len(left))
            except ValueError as exc:
                raise ValueError(
                    f"CH-A undefined in {space} space for labels {(names[a], names[b])!r}: {exc}"
                ) from exc
            if ratio < 3 and variance[i] == 0:
                raise FloatingPointError(
                    f"CH-A squared radii unresolved in {space} for labels {(names[a], names[b])!r}"
                )
            fixed[i] = min(ratio, 3.0)
    # At r >= 3 tanh rounds to 1 in float64. Avoid even differentiating
    # sqrt(0) or an unbounded quotient on the saturated branch.
    saturated = torch.where(
        small, fixed >= 3, between.detach() >= 3 * variance.detach().sqrt()
    )
    scale = torch.where(saturated, 1.0, variance).sqrt()
    ratio = torch.where(saturated, 3.0, between / scale)
    # The exact ratio fixes the forward value when subtraction lost
    # significant digits. Keep the differentiable variation of r.
    ratio = torch.where(small, fixed + (ratio - ratio.detach()), ratio)
    return torch.tanh((4.432010535838295 / 4) * ratio * torch.exp(ratio))


def _scores(points, partition, names, pairs, tau, space):
    """Group n x class comparisons into equally weighted unordered pairs."""
    import torch

    ids, counts, _ = partition
    unit = _projection_unit(points, "Label T&C", allow_collapsed=True)
    residuals, base, means = centered_groups(points, partition, unit)
    centers = base + means
    centers = centers - centers[0]
    own = residuals.square().sum(dim=1)
    a, b = pairs
    count = counts[:, None] + counts
    gap = (centers[:, None] - centers[None, :]).square().sum(dim=2)
    fraction = counts[None, :] / count
    between = fraction * fraction.T * gap
    within = torch.zeros_like(counts).index_add(0, ids, own)
    radius = between + (within[:, None] + within) / count

    def average(values):
        sums = torch.zeros_like(count).index_add(0, ids, values)
        return (sums[a, b] + sums[b, a]) / count[a, b]

    # For member i of class A, compare with every B using the dot
    # product of its own residual and (center_A - center_B).
    dot = residuals @ centers.T
    cross = 2 * (dot.gather(1, ids[:, None]) - dot)
    if tau is not None:
        bad = radius[a, b] <= 0
        if bad.any():
            u, v = pairs[:, bad.nonzero()[0, 0]].tolist()
            raise ValueError(
                f"DSC requires positive scatter in {space} space for labels {(names[u], names[v])!r}"
            )
        # Discarded self-class comparisons may have zero scatter.
        scale = radius.fill_diagonal_(1.0)
        return average(torch.sigmoid(((gap[ids] + cross) / scale[ids]) / tau))

    # Squared distance to the pair mean is ||residual + f * gap_vector||².
    f = fraction[ids]
    radii = own[:, None] + f * (cross + f * gap[ids])
    variance = average((radii - radius[ids]).square())
    return _ch_a(
        between[a, b], variance, radius[a, b], points, ids, names, pairs, space
    )


def prepare_l_tnc(runner, label, objective, temperature):
    """Cache only the immutable original scores, keyed by label partition and temperature."""
    import torch

    direction = "mean" if objective is None else objective
    if not isinstance(direction, str) or direction not in _DIRECTIONS:
        raise ValueError(f"Label T&C objective must be one of {_DIRECTIONS}")
    params = runner._metrics[0].params
    tau = None
    if params["cvm"] == "dsc":
        tau = validate_positive_real(
            0.05 if temperature is None else temperature, "temperature"
        )
        if tau < np.finfo(float).tiny:
            raise ValueError("temperature is too small for float64")
    if label is None:
        raise ValueError("label is required for Label T&C")
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    if np.iscomplexobj(runner.orig):
        raise TypeError("Label T&C requires real coordinates")
    with torch.inference_mode(False), torch.no_grad():
        names, first, ids, counts = label_partition(label, len(runner.orig), 2, runner)
        partition = (
            torch.from_numpy(ids.reshape(-1)),
            torch.from_numpy(counts.astype(np.float64)),
            torch.from_numpy(first),
        )
        names = names.tolist()
        pairs = torch.triu_indices(len(names), len(names), offset=1, device="cpu")
        key = (partition[0].numpy().tobytes(), tau)
        cached = getattr(runner, "_l_tnc_target", None)
        if cached is None or cached[0] != key:
            points = torch.tensor(runner.orig, dtype=torch.float64, device="cpu")
            target = _scores(points, partition, names, pairs, tau, "original")
            if not torch.isfinite(target).all():
                raise FloatingPointError("Nonfinite original Label T&C scores")
            runner._l_tnc_target = (key, target)
        else:
            target = cached[1]
    return partial(
        _loss,
        partition=partition,
        names=names,
        pairs=pairs,
        tau=tau,
        target=target,
        direction=direction,
        author=params.get("dsc_scale") == "author",
    )


def _loss(
    emb, history=None, *, partition, names, pairs, tau, target, direction, author
):
    if tau is not None:
        from ._label_cpu import planar_loss

        def reference(y):
            return _reference(
                y, None, partition, names, pairs, tau, target, direction, author
            )

        value = planar_loss(
            emb, partition, tau, target, direction, author, history, reference
        )
        if value is not None:
            return value
    return _reference(
        emb, history, partition, names, pairs, tau, target, direction, author
    )


def _reference(emb, history, partition, names, pairs, tau, target, direction, author):
    import torch

    points = emb.cpu().double()
    projected = _scores(points, partition, names, pairs, tau, "embedding")
    delta = target - projected
    if author:
        delta = 2 * delta
    lt = torch.relu(delta).mean()
    lc = torch.relu(-delta).mean()
    if not torch.isfinite(lt + lc):
        raise FloatingPointError("Nonfinite Label T&C loss")
    if history is not None:
        prefix = "soft_label_" if tau is not None else "label_"
        for key, penalty in zip(_DIRECTIONS[:2], (lt, lc), strict=True):
            history.setdefault(prefix + key, []).append(1.0 - penalty.item())
    value = (
        (lt + lc) / 2
        if direction == "mean"
        else (lt if direction == "trustworthiness" else lc)
    )
    return value.to(dtype=emb.dtype).to(emb.device)
