"""Refine fixed PCA starts with soft Spearman or Pearson and evaluate exact scores."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_tnc import DATASETS, STEPS, TEMPERATURES, K, inputs, peak_mib
else:
    from benchmark_tnc import DATASETS, STEPS, TEMPERATURES, K, inputs, peak_mib


def run(name, baseline, output, metric):
    x, labels, rows, initial = inputs(name, baseline)
    runner = ZADU([make_spec(metric)], x)
    evaluator = ZADU(
        [
            make_spec("srho"),
            make_spec("pr"),
            make_spec("tnc", k=K, tie_method="expected"),
            make_spec("lcmc", k=K, tie_method="index"),
        ],
        x,
    )

    def evaluate(y):
        return {
            key: value
            for result in evaluator.measure(y)
            for key, value in result.items()
        }

    lr = 0.03 * float(initial.std())
    start = evaluate(initial)
    np.savez_compressed(
        output / f"{name}.npz", x=x, labels=labels, rows=rows, initial=initial
    )
    print(name, len(x), start, flush=True)
    for temperature in TEMPERATURES if metric == "srho" else (None,):
        tag = f"{name}-srho-{temperature:.2f}" if temperature else f"{name}-pr"
        y = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
        runner.loss(y, temperature=temperature).backward()
        assert torch.isfinite(y.grad).all()
        begin = perf_counter()
        final, h = runner.optimize(
            init=initial,
            steps=STEPS,
            lr=lr,
            temperature=temperature,
            return_history=True,
        )
        elapsed = perf_counter() - begin
        for values in h.values():
            assert len(values) == STEPS + 1 and np.isfinite(values).all()
        assert np.isfinite(final).all()
        key = "soft_spearman_rho" if temperature else "pearson_r"
        np.testing.assert_allclose(h[key], 1 - np.asarray(h["loss"]), atol=1e-14)
        end = evaluate(final)
        record = dict(
            metric=metric,
            dataset=name,
            n=len(x),
            k=K,
            steps=STEPS,
            lr=lr,
            temperature=temperature,
            initial=start,
            final=end,
            loss_initial=h["loss"][0],
            loss_final=h["loss"][-1],
            grad_norm=y.grad.norm().item(),
            seconds=elapsed,
            process_peak_mib=peak_mib(),
            torch_version=torch.__version__,
            threads=torch.get_num_threads(),
        )
        np.savez_compressed(output / f"{tag}.npz", final=final, **h)
        (output / f"{tag}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(tag, round(elapsed, 2), end, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--metric", choices=("srho", "pr"), default="srho")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in (args.dataset,) if args.dataset else DATASETS:
            run(name, args.baseline, args.output, args.metric)
