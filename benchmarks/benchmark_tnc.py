"""Refine fixed PCA starts with T&C, CA-T&C, MRRE, LCMC, NH, ND or DSC and evaluate exact scores."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .differentiable_data import dataset
else:
    from differentiable_data import dataset


DATASETS = ("iris", "mnist", "fashion", "digits", "coil20")
TEMPERATURES = (0.02, 0.05, 0.10)
DIRECTIONS = ("trustworthiness", "continuity", "mean")
K = 10
STEPS = 100


def inputs(name, baseline):
    if name == "digits":
        x, labels = load_digits(return_X_y=True)
        return (
            x,
            labels,
            np.arange(len(x)),
            PCA(n_components=2, svd_solver="full").fit_transform(x),
        )
    x, labels, rows = dataset(name, baseline / "raw", False)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        return x, labels, rows, saved["pca"]


def peak_mib():
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def run(name, baseline, output, metric="tnc", graph_mode=None):
    x, labels, rows, initial = inputs(name, baseline)
    spec = make_spec("tnc", k=K, tie_method="expected")
    mrre = metric == "mrre"
    directions = ("false", "missing", "mean") if mrre else DIRECTIONS
    specs = [spec]
    if metric in {"mrre", "ca_tnc", "lcmc", "nh", "nd", "dsc"}:
        specs.append(
            make_spec("mrre", k=K, normalization="theoretical", tie_method="index")
        )
    if metric in {"lcmc", "nh", "nd", "dsc", "ca_tnc"}:
        if metric != "ca_tnc":
            directions = (None,)
        specs.append(make_spec("lcmc", k=K, tie_method="index"))
    supervised = {"label": labels} if metric in {"nh", "ca_tnc", "dsc"} else {}
    if supervised:
        specs.append(make_spec("nh", k=K, tie_method="index"))
    if metric == "dsc":
        specs.append(make_spec("dsc", tie_method="strict"))
    if metric == "ca_tnc":
        specs.append(make_spec("ca_tnc", k=K, tie_method="expected"))
    if metric == "nd":
        specs.append(make_spec("nd", k=K, graph_mode=graph_mode))
    runner = ZADU([specs[-1]], x)
    evaluator = ZADU(specs, x)

    def evaluate(y):
        return {
            key: value
            for result in evaluator.measure(y, **supervised)
            for key, value in result.items()
        }

    lr = 0.03 * float(initial.std())
    start = evaluate(initial)
    np.savez_compressed(
        output / f"{name}.npz", x=x, labels=labels, rows=rows, initial=initial
    )
    print(name, len(x), start, flush=True)
    for temperature in TEMPERATURES:
        for objective in directions:
            tag = f"{name}-{objective or graph_mode or metric}-{temperature:.2f}"
            if metric == "ca_tnc":
                tag = f"{name}-ca-{objective}-{temperature:.2f}"
            kwargs = dict(objective=objective, temperature=temperature)
            y = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
            runner.loss(y, **kwargs, **supervised).backward()
            assert torch.isfinite(y.grad).all()
            begin = perf_counter()
            loss = runner.loss(y, **kwargs, **supervised)
            forward = perf_counter() - begin
            before = perf_counter()
            grad = torch.autograd.grad(loss, y)[0]
            backward = perf_counter() - before
            np.testing.assert_allclose(grad.numpy(), y.grad.numpy(), atol=1e-12)
            begin = perf_counter()
            final, h = runner.optimize(
                init=initial,
                steps=STEPS,
                lr=lr,
                return_history=True,
                **kwargs,
                **supervised,
            )
            elapsed = perf_counter() - begin
            for values in h.values():
                assert len(values) == STEPS + 1 and np.isfinite(values).all()
            assert np.isfinite(final).all()
            end = evaluate(final)
            with torch.no_grad():
                scores = [
                    runner.loss(
                        torch.from_numpy(final),
                        objective=key,
                        temperature=temperature,
                        **supervised,
                    ).item()
                    for key in directions[:2]
                ]
            selected = (
                np.mean(scores)
                if objective == "mean"
                else scores[directions.index(objective)]
            )
            np.testing.assert_allclose(
                [loss.item(), selected], [h["loss"][0], h["loss"][-1]], atol=1e-12
            )
            if metric == "nd":
                soft_final = {"neighbor_dissimilarity": float(np.sqrt(selected))}
                np.testing.assert_allclose(
                    h["soft_neighbor_dissimilarity"],
                    np.sqrt(h["loss"]),
                    rtol=0,
                    atol=1e-12,
                )
            elif metric in {"nh", "dsc"}:
                key = "neighborhood_hit" if metric == "nh" else "distance_consistency"
                soft_final = {key: 1.0 - selected}
                np.testing.assert_allclose(
                    h["soft_" + key],
                    1.0 - np.array(h["loss"]),
                    atol=1e-13,
                    rtol=0,
                )
            elif metric == "lcmc":
                soft_final = {"lcmc": 1.0 - K / (len(x) - 1) - selected}
                np.testing.assert_allclose(
                    h["soft_lcmc"],
                    1.0 - K / (len(x) - 1) - np.array(h["loss"]),
                    atol=1e-13,
                )
            else:
                soft_final = dict(
                    zip(
                        [
                            ("mrre_" if mrre else "ca_" if metric == "ca_tnc" else "")
                            + key
                            for key in directions[:2]
                        ],
                        (1 - np.array(scores)).tolist(),
                        strict=True,
                    )
                )
            record = dict(
                metric=metric,
                dataset=name,
                n=len(x),
                k=K,
                steps=STEPS,
                lr=lr,
                **kwargs,
                initial=start,
                final=end,
                soft_final=soft_final,
                loss_initial=h["loss"][0],
                loss_final=h["loss"][-1],
                grad_norm=grad.norm().item(),
                seconds=elapsed,
                forward=forward,
                backward=backward,
                process_peak_mib=peak_mib(),
                torch_version=torch.__version__,
                threads=torch.get_num_threads(),
            )
            if metric == "nd":
                record["graph_mode"] = graph_mode
            np.savez_compressed(output / f"{tag}.npz", final=final, **h)
            (output / f"{tag}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(tag, round(elapsed, 2), end, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument(
        "--metric",
        choices=("tnc", "ca_tnc", "mrre", "lcmc", "nh", "nd", "dsc"),
        default="tnc",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in (DATASETS if args.dataset is None else [args.dataset]):
            modes = ("directed", "undirected") if args.metric == "nd" else (None,)
            for mode in modes:
                run(name, args.baseline, args.output, args.metric, mode)
