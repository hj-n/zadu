"""Experimental full-batch coordinate optimization."""

from numbers import Integral

import numpy as np

from .measures.utils.validation import (
    as_finite_2d,
    positive_count,
    validate_positive_real,
)


def _initial_coordinates(orig, init, n_components, random_state):
    if n_components is not None:
        n_components = positive_count(n_components, "n_components")
    if random_state is not None:
        if isinstance(random_state, bool) or not isinstance(random_state, Integral):
            raise TypeError("random_state must be a nonnegative integer or None")
        if random_state < 0:
            raise ValueError("random_state must be nonnegative")
    if isinstance(init, str):
        width = n_components or 2
        if init == "random":
            return np.random.default_rng(random_state).standard_normal(
                (len(orig), width)
            )
        if init != "pca":
            raise ValueError("init must be 'pca', 'random', or a coordinate array")
        if width > min(orig.shape):
            raise ValueError("PCA n_components cannot exceed min(orig.shape)")
        from sklearn.decomposition import PCA

        return PCA(n_components=width, svd_solver="full").fit_transform(
            np.asarray(orig, dtype=np.float64)
        )

    points = as_finite_2d(init, "init")
    if np.iscomplexobj(points):
        raise TypeError("init must contain real coordinates")
    if len(points) != len(orig):
        raise ValueError("init and orig must have the same number of rows")
    if n_components is not None and points.shape[1] != n_components:
        raise ValueError("init width does not match n_components")
    return points


def optimize(
    runner,
    init,
    *,
    label,
    n_components,
    steps,
    lr,
    random_state,
    return_history,
    direction,
    temperature,
    device="cpu",
):
    if not isinstance(device, str) or device not in ("cpu", "mps"):
        raise ValueError("device must be 'cpu' or 'mps'")
    steps = positive_count(steps, "steps")
    lr = validate_positive_real(lr, "lr")
    if not isinstance(return_history, bool):
        raise TypeError("return_history must be a boolean")
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise ImportError(
            "ZADU.optimize requires PyTorch. Install zadu[torch]."
        ) from exc

    score_key = runner._definitions[0].id
    label_tnc = runner._definitions[0].alias == "l_tnc"
    rank_objective = runner._definitions[0].alias in {
        "tnc",
        "ca_tnc",
        "mrre",
        "lcmc",
        "nh",
        "nd",
        "srho",
        "topo",
    }
    if score_key == "internal_validation_measure":
        score_key = runner._metrics[0].params["measure"]
    elif (
        not rank_objective
        and not label_tnc
        and score_key
        not in {
            "kl_divergence",
            "class_angular_distortion_index",
            "distance_consistency",
        }
        and np.all(runner.orig == runner.orig[0])
    ):
        raise ValueError(
            "The objective is undefined when all original distances are zero"
        )
    if isinstance(init, torch.Tensor):
        if init.is_complex():
            raise TypeError("init must contain real coordinates")
        init = init.detach().cpu().double().numpy()
    initial = _initial_coordinates(runner.orig, init, n_components, random_state)
    # Own the storage even when the caller supplied a NumPy view or a tensor.
    initial = np.array(initial, dtype=np.float64, order="C", copy=True)
    ca_classes = None
    if runner._definitions[0].alias == "ca_tnc":
        from ._rank_loss import rank_labels

        ca_classes, _ = rank_labels(initial, label, class_aware=True)
    nh_target = None
    if score_key == "neighborhood_hit":
        from ._rank_loss import prepare_nh

        nh_target = prepare_nh(initial, label, runner._metrics[0].params["k"])
    constant_nh = nh_target is not None and nh_target.constant_hit is not None
    full_graph = (
        runner._definitions[0].alias in {"lcmc", "nd"}
        and runner._metrics[0].params["k"] == len(initial) - 1
    )
    if not (full_graph or constant_nh) and np.all(initial == initial[0]):
        raise ValueError("All initial points coincide. Choose a noncollapsed init.")

    if device == "mps":
        from ._optimization_mps import optimize_mps

        return optimize_mps(
            runner,
            initial,
            label,
            steps,
            lr,
            return_history,
            direction,
            temperature,
            nh_target,
            ca_classes,
            full_graph or constant_nh,
        )

    with torch.inference_mode(False), torch.enable_grad():
        y = torch.from_numpy(initial).requires_grad_()
        if score_key == "gap_index":
            from ._gi_loss import optimize_gap

            if label is not None:
                raise ValueError("gi does not use label")
            return optimize_gap(
                runner, y, direction, temperature, steps, lr, return_history
            )
        adam = torch.optim.Adam([y], lr=lr)
        losses = []
        ch_scores = []
        soft_history = {} if return_history else None
        if score_key in {"calinski_harabasz", "davies_bouldin"}:
            from ._ivm_loss import ch_loss, groups

            partition = groups(y, label)

        if score_key == "class_angular_distortion_index":
            from ._cadi_loss import prepare_cadi

            angular = prepare_cadi(runner, y, label)

        if score_key == "distance_consistency":
            from ._dsc_loss import dsc_loss, prepare_dsc

            dsc_args = prepare_dsc(y, label, temperature)

        if label_tnc:
            from ._l_tnc_loss import prepare_l_tnc

            label_objective = prepare_l_tnc(runner, label, direction, temperature)

        def objective():
            if label_tnc:
                if not torch.isfinite(y).all():
                    raise FloatingPointError("Nonfinite Label T&C coordinates")
                return label_objective(y, soft_history)
            if score_key == "distance_consistency":
                if not torch.isfinite(y).all():
                    raise FloatingPointError("Nonfinite DSC coordinates")
                return dsc_loss(y, *dsc_args)
            if rank_objective:
                from ._rank_loss import rank_loss

                if label is not None and nh_target is None and ca_classes is None:
                    raise ValueError(
                        f"{runner._definitions[0].alias} does not use label"
                    )
                if not torch.isfinite(y).all():
                    raise FloatingPointError("Nonfinite rank loss coordinates")
                if score_key == "topographic_product":
                    from ._topo_loss import topo_loss

                    return topo_loss(runner, y, soft_history)
                if runner._definitions[0].alias == "srho":
                    from ._srho_loss import srho_loss

                    return srho_loss(runner, y, temperature, soft_history)
                return rank_loss(
                    runner,
                    y,
                    direction,
                    temperature,
                    soft_history,
                    nh_target=nh_target,
                    ca_classes=ca_classes,
                )
            if score_key == "class_angular_distortion_index":
                if not torch.isfinite(y).all():
                    raise FloatingPointError("Nonfinite CADI coordinates")
                return angular(y)
            if score_key == "davies_bouldin":
                from ._db_loss import db_loss

                return db_loss(y, partition, runner._metrics[0].params)
            if score_key != "calinski_harabasz":
                return runner.loss(y, label=label)
            value, score = ch_loss(y, partition, report=return_history)
            if return_history:
                ch_scores.append(score)
            return value

        for step in range(steps):
            adam.zero_grad(set_to_none=True)
            loss = objective()
            # At a congruent start Adam can amplify SVD roundoff into a
            # macroscopic step. Leave a numerical zero fixed, keeping the
            # measured residual and the full history length.
            if (
                step == 0
                and score_key == "procrustes"
                and loss.item() <= (32 * torch.finfo(y.dtype).eps) ** 2
            ):
                if return_history:
                    losses.extend([loss.item()] * steps)
                break
            if return_history:
                losses.append(loss.item())
            loss.backward()
            if not torch.isfinite(y.grad).all():
                raise FloatingPointError(f"Nonfinite gradient at step {step + 1}")
            adam.step()
        # The last loop loss precedes the final update.
        with torch.no_grad():
            final = objective().item()
        result = y.detach().numpy().copy()
    if not return_history:
        return result
    losses.append(final)
    if rank_objective or label_tnc:
        return result, {"loss": losses, **soft_history}
    if score_key == "calinski_harabasz":
        return result, {"loss": losses, score_key: ch_scores}
    if score_key == "distance_consistency":
        return result, {
            "loss": losses,
            "soft_distance_consistency": [1.0 - v for v in losses],
        }
    scores = np.asarray(losses)
    if score_key in {"pearson_r", "silhouette"}:
        scores = 1.0 - scores
    elif score_key in {"stress", "scale_normalized_stress", "non_metric_stress"}:
        scores = np.sqrt(scores)
    return result, {"loss": losses, score_key: scores.tolist()}
