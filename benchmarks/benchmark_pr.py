"""Refine the saved PCA layouts with Pearson loss and rescore all three objectives."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from zadu import ZADU

if __package__:
    from .benchmark_sn_stress import profile
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_sn_stress import profile
    from differentiable_data import DATASETS, dataset


def run(name, raw, baseline, output):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, raw, False)
    arrays = dict(rows=rows, labels=labels)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        for stage in ("pca", "stress", "sn"):
            arrays[stage] = saved[stage]
    initial = arrays["pca"]
    u = pdist(x)
    evaluator = ZADU(
        [
            {"id": "pr"},
            {"id": "stress"},
            {"id": "sn_stress"},
            {"id": "tnc", "params": {"k": 10}},
        ],
        x,
    )

    def evaluate(y):
        pr, ordinary, fitted, tnc = evaluator.measure(y)
        independent = np.corrcoef(u, pdist(y))[0, 1]
        np.testing.assert_allclose(pr["pearson_r"], independent, atol=1e-12, rtol=0)
        return {**pr, **ordinary, **fitted, **tnc, "independent_r": float(independent)}

    result = dict(name=name, shape=list(x.shape), steps=200)
    for stage in ("pca", "stress", "sn"):
        result[stage] = evaluate(arrays[stage])
    runner = ZADU([{"id": "pr"}], x)
    for mode, factor, lr in (("pr", 1, 0.1), ("large", 10, 0.1), ("large_lr", 10, 1.0)):
        start = perf_counter()
        final, history = runner.optimize(
            init=initial * factor, steps=200, lr=lr, return_history=True
        )
        seconds = perf_counter() - start
        scores = evaluate(final)
        curve = np.array(history["pearson_r"])
        np.testing.assert_allclose(
            curve[[0, -1]],
            [result["pca"]["pearson_r"], scores["pearson_r"]],
            atol=1e-12,
            rtol=0,
        )
        assert np.isfinite(curve).all() and len(curve) == 201
        np.testing.assert_allclose(1 - curve, history["loss"], atol=1e-14, rtol=0)
        result[mode] = dict(
            **scores,
            init_factor=factor,
            lr=lr,
            seconds=seconds,
            best_step=int(curve.argmax()),
            rms_movement=float(
                np.sqrt(np.mean(np.sum((final / factor - initial) ** 2, axis=1)))
            ),
        )
        arrays[mode] = final
        arrays[mode + "_history"] = curve
        arrays[mode + "_loss"] = history["loss"]
        print(name, mode, scores["pearson_r"], f"{seconds:.2f}s", flush=True)
    result.update(profile(runner, initial))
    np.savez_compressed(output / f"{name}.npz", **arrays)
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", required=True, type=Path, help="Stress benchmark raw cache"
    )
    parser.add_argument(
        "--baseline", required=True, type=Path, help="SN-Stress benchmark output"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.raw.resolve().parent):
        parser.error("Use a separate output directory to preserve both baselines")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.raw, args.baseline, args.output)


if __name__ == "__main__":
    main()
