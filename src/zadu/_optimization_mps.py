"""Bounded asynchronous Adam windows for the 2D Metal training kernels."""

import math

import numpy as np

from . import _profile_mps, _rank_loss, _rank_mps, _training_mps
from ._pair_loss import HOST_OBJECTIVES

_WINDOW = 16
_PAIRS = {"stress", "sn_stress", "pr", "kl_div"}
_RANKS = {"tnc", "ca_tnc", "mrre", "lcmc", "nh", "nd"}


class _Objective:
    """Prepare immutable targets and labels once per optimization."""

    def __init__(
        self, runner, y, direction, temperature, nh_target, ca_classes, history, label
    ):
        self.runner = runner
        self.metric = metric = runner._definitions[0].alias
        self.n = len(y)
        self.direction = direction
        self.temperature = temperature
        self.nh_target = nh_target
        self.ca_classes = ca_classes
        self.history = history
        self.split = False
        self.inputs = None
        self.profile = None
        self.window = _WINDOW
        if _profile_mps.supports(metric, runner._metrics[0].params):
            self.profile = _profile_mps.prepare(runner, y, label, temperature)
            self.inputs = self.profile.kernel
            return
        native = 128 <= self.n <= 32768 and _training_mps._library() is not None
        if metric == "nm_stress":
            return
        if metric in _PAIRS:
            if not native:
                return
            if metric == "kl_div":
                from ._kl_loss import _target

                target = _target(runner, y)
            else:
                from ._pair_loss import _target

                target = _target(runner, y, metric=metric)
            # Extreme stress units may have no representable reciprocal
            # in float32. Never send that scalar to a speculative kernel.
            if metric != "stress" or 1e-12 <= target.unit <= 1e12:
                self.inputs = _training_mps.pair_inputs(target, metric)
            return
        self.k = runner._metrics[0].params["k"]
        self.projected, self.original, self.tau = _rank_loss._settings(
            metric, metric, direction, temperature
        )
        self.split = history and self.projected and self.original
        # The hinge and absolute-value derivatives can require a checked
        # step. Shorter windows bound discarded work in that case.
        if self.original:
            self.window = min(4, _WINDOW)
        if not native or not _rank_mps.supported(self.n, self.k, self.tau):
            return
        if metric == "nd":
            self.inputs = _rank_mps.nd_inputs(runner, y, self.k, self.tau)
        else:
            target = (
                nh_target
                if metric == "nh"
                else _rank_loss._target(
                    runner, self.k, self.projected and metric != "lcmc", metric
                )
            )
            self.inputs = _rank_mps.rank_inputs(
                runner, y, target, metric, ca_classes, self.projected, self.original
            )

    def enqueue(self, y):
        peak, scale = _training_mps.bounds(y)
        projected = None
        if self.profile is not None:
            loss, grad = self.profile.enqueue(y)
        elif self.metric in _PAIRS:
            mode, u, aux, unit = self.inputs
            if mode in (0, 3):
                scale = 1.0 / unit
            loss, grad = _training_mps.pair_step(y, mode, u, aux, scale)
        elif self.metric == "nd":
            loss, grad = _rank_mps.nd_step(y, self.k, self.tau, self.inputs)
        else:
            loss, grad, projected = _rank_mps.rank_step(
                y, self.k, self.tau, self.inputs, split=self.split
            )
        return (loss, peak, projected) if self.split else (loss, peak), grad

    def valid(self, loss, peak, *parts):
        if self.metric in _PAIRS:
            mode, _, _, unit = self.inputs
            return _training_mps.safe_pair_scale(
                mode, unit, peak
            ) and _training_mps.safe_pair_loss(mode, loss)
        return (
            1e-8 <= peak <= 1e8
            and 0 <= loss < math.inf
            and all(map(math.isfinite, parts))
        )

    def checked(self, y):
        """Re-evaluate only an untrusted step using the original safeguards."""
        import torch

        if not torch.isfinite(y).all():
            raise FloatingPointError("Nonfinite MPS coordinates")
        with torch.enable_grad():
            points = y.detach().requires_grad_()
            history = {} if self.split else None
            if self.profile is not None:
                loss = self.profile.reference(points)
            elif self.metric in _PAIRS or self.metric == "nm_stress":
                loss = self.runner.loss(points)
            else:
                loss = _rank_loss.rank_loss(
                    self.runner,
                    points,
                    self.direction,
                    self.temperature,
                    history,
                    nh_target=self.nh_target,
                    ca_classes=self.ca_classes,
                )
            (grad,) = torch.autograd.grad(loss, points)
        if not torch.isfinite(grad).all() or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite MPS objective or gradient")
        row = [loss.item(), 0.0]
        if self.split:
            row.append(1.0 - history[self.keys()[0]][0])
        return row, grad

    def keys(self):
        if self.metric == "mrre":
            return "soft_mrre_false", "soft_mrre_missing"
        prefix = "soft_ca_" if self.metric == "ca_tnc" else "soft_"
        return prefix + "trustworthiness", prefix + "continuity"

    def report(self, rows):
        loss = np.asarray([r[0] for r in rows], dtype=float)
        values = {"loss": loss.tolist()}
        if self.profile is not None:
            if self.metric == "dsc":
                values["soft_distance_consistency"] = (1.0 - loss).tolist()
            elif self.metric == "ivm":
                values["silhouette"] = (1.0 - loss).tolist()
            else:
                values[self.runner._definitions[0].id] = loss.tolist()
        elif self.metric in _PAIRS or self.metric == "nm_stress":
            score = loss
            if self.metric == "pr":
                score = 1.0 - loss
            elif self.metric != "kl_div":
                score = np.sqrt(loss)
            values[self.runner._definitions[0].id] = score.tolist()
        elif self.metric == "nh":
            values["soft_neighborhood_hit"] = (1.0 - loss).tolist()
        elif self.metric == "nd":
            values["soft_neighbor_dissimilarity"] = np.sqrt(loss).tolist()
        elif self.metric == "lcmc":
            values["soft_lcmc"] = (1.0 - self.k / (self.n - 1) - loss).tolist()
        else:
            first, second = self.keys()
            projected = np.asarray([r[2] for r in rows]) if self.split else loss
            if self.projected:
                values[first] = (1.0 - projected).tolist()
            if self.original:
                values[second] = (
                    1.0 - (2 * loss - projected if self.split else loss)
                ).tolist()
        return values


def _adam(state, grad, step, lr):
    """Match torch.optim.Adam(foreach=False) without modifying a checkpoint."""
    import torch

    y, m, v = state
    m = torch.lerp(m, grad, 0.1)
    v = v.mul(0.999).addcmul_(grad, grad, value=0.001)
    denom = v.sqrt().div_(math.sqrt(1.0 - 0.999**step)).add_(1e-8)
    y = torch.addcdiv(y, m, denom, value=-lr / (1.0 - 0.9**step))
    return y, m, v


def _run(obj, y, steps, lr):
    import torch

    state = (y, torch.zeros_like(y), torch.zeros_like(y))
    rows = []
    start = 0
    window = obj.window
    while start <= steps:
        if obj.inputs is None:
            checkpoints, host = [state], [None]
        else:
            # No scalar reads inside this loop. Each speculative update owns
            # its coordinates and both moments until the window is validated.
            checkpoints = []
            records = []
            stop = min(steps + 1, start + window)
            for i in range(start, stop):
                checkpoints.append(state)
                record, grad = obj.enqueue(state[0])
                records.extend(record)
                if i < steps:
                    state = _adam(state, grad, i + 1, lr)
            host = torch.stack(records).view(stop - start, -1).cpu().tolist()

        for index, row in enumerate(host):
            checked = row is None or not obj.valid(*row)
            if checked:
                # Discard this update and the dependent suffix. Keep the
                # valid prefix, including the global Adam bias-correction step.
                state = checkpoints[index]
                row, grad = obj.checked(state[0])
            if (
                start == 0
                and obj.metric == "proc"
                and row[0] <= (32 * torch.finfo(y.dtype).eps) ** 2
            ):
                # Match the CPU congruence guard, including a checked retry.
                result = y.cpu().numpy().copy()
                return (
                    (result, obj.report([row] * (steps + 1))) if obj.history else result
                )
            if obj.history:
                rows.append(row)
            start += 1
            if checked:
                if start <= steps:
                    state = _adam(state, grad, start, lr)
                window = 1
                break
        else:
            window = min(obj.window, window * 2)
    if not torch.isfinite(state[2]).all():
        raise FloatingPointError("Nonfinite MPS Adam second moment")
    result = state[0].cpu().numpy().copy()
    return (result, obj.report(rows)) if obj.history else result


def optimize_mps(
    runner,
    initial,
    label,
    steps,
    lr,
    history,
    direction,
    temperature,
    nh_target,
    ca_classes,
    constant,
):
    import torch

    metric = runner._definitions[0].alias
    if (
        metric not in _PAIRS | _RANKS | HOST_OBJECTIVES | {"nm_stress"}
        and not _profile_mps.supports(metric, runner._metrics[0].params)
    ) or (metric == "kl_div" and runner._metrics[0].params["method"] != "tsne"):
        raise NotImplementedError(
            f"MPS optimization does not support this {metric} specification. Use device='cpu'."
        )
    if (
        label is not None
        and nh_target is None
        and ca_classes is None
        and metric not in {"cadi", "ivm", "dsc", "l_tnc"}
    ):
        raise ValueError(f"{metric} does not use label")
    if initial.shape[1] != 2:
        raise ValueError("MPS optimization requires two embedding dimensions")
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS is unavailable. Use device='cpu' or a Mac with MPS support."
        )
    limits = np.finfo(np.float32)
    if not float(limits.tiny) <= lr <= float(limits.max) / 10.0:
        raise ValueError("lr is outside the float32 Adam range")
    with np.errstate(over="ignore"):
        initial = initial.astype(np.float32)
    if not np.isfinite(initial).all():
        raise ValueError("init exceeds the float32 range")
    if not constant and np.all(initial == initial[0]):
        raise ValueError(
            "All initial points coincide in float32. Choose a noncollapsed init."
        )
    with (
        torch.inference_mode(False),
        torch.no_grad(),
        torch.autocast(device_type="mps", enabled=False),
    ):
        y = torch.from_numpy(initial).to("mps")
        if metric in HOST_OBJECTIVES:
            return _hybrid(runner, y, label, steps, lr, history, direction, temperature)
        obj = _Objective(
            runner, y, direction, temperature, nh_target, ca_classes, history, label
        )
        if constant:
            obj.inputs = None
        return _run(obj, y, steps, lr)


def _hybrid(runner, y, label, steps, lr, return_history, direction, temperature):
    """Keep exact geometry on the host. Transfer coordinates and gradients
    once per update and keep Adam moments on the requested device.
    """
    import torch

    from ._gi_loss import GapObjective
    from ._l_tnc_loss import prepare_l_tnc
    from ._srho_loss import srho_loss
    from ._topo_loss import topo_loss

    metric = runner._definitions[0].alias
    history = {"loss": []} if return_history else None
    if metric == "gi":
        objective = GapObjective(runner, direction, temperature)
        best = math.inf
    elif metric == "l_tnc":
        objective = prepare_l_tnc(runner, label, direction, temperature)
    state = (y, torch.zeros_like(y), torch.zeros_like(y))
    for step in range(steps + 1):
        points = state[0].cpu()
        if not torch.isfinite(points).all():
            raise FloatingPointError("Nonfinite MPS coordinates")
        with torch.set_grad_enabled(step < steps):
            points.requires_grad_(step < steps)
            if metric == "srho":
                loss = srho_loss(runner, points, temperature, history)
            elif metric == "topo":
                loss = topo_loss(runner, points, history)
            elif metric == "l_tnc":
                loss = objective(points, history)
            else:
                loss, score = objective(points)
                if history is not None:
                    history.setdefault("gap_index", []).append(score)
                if score < best:
                    best = score
                    result = points.detach().numpy().copy()
            if history is not None:
                history["loss"].append(loss.item())
            if step < steps:
                (grad,) = torch.autograd.grad(loss, points)
                if not torch.isfinite(grad).all():
                    raise FloatingPointError(f"Nonfinite gradient at step {step+1}")
                state = _adam(state, grad.to(y.device), step + 1, lr)
    if not torch.isfinite(state[2]).all():
        raise FloatingPointError("Nonfinite MPS Adam second moment")
    if metric != "gi":
        result = points.numpy().copy()
    return (result, history) if return_history else result
