"""Compare SN-Stress to saved Stress runs on the same rows and PCA coordinates."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from zadu import ZADU

if __package__:
    from .differentiable_data import DATASETS, dataset
else:
    from differentiable_data import DATASETS, dataset

KEY = "scale_normalized_stress"


def profile(runner, initial, *, label=None):
    """Time warm full-batch passes on CPU, excluding Adam and scoring."""
    y = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
    times = []
    for _ in range(12):
        y.grad = None
        start = perf_counter()
        loss = runner.loss(y, label=label)
        middle = perf_counter()
        loss.backward()
        end = perf_counter()
        times.append(((middle - start) * 1000, (end - middle) * 1000))
    forward, backward = zip(*times[2:], strict=True)
    return dict(forward_ms=median(forward), backward_ms=median(backward))


def run(name, baseline, output):
    print(f"{name} starting", flush=True)
    x, labels, rows = dataset(name, baseline / "raw", False)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        initial, previous = saved["pca"], saved["final"]
        prior_stress = saved["stress"][-1]
    u = pdist(x)
    evaluator = ZADU(
        [{"id": "stress"}, {"id": "sn_stress"}, {"id": "tnc", "params": {"k": 10}}], x
    )

    def evaluate(y):
        ordinary, fitted, tnc = evaluator.measure(y)
        v = pdist(y)
        a = (u @ v) / (v @ v)
        reference = np.linalg.norm(u - a * v) / np.linalg.norm(u)
        np.testing.assert_allclose(fitted[KEY], reference, atol=1e-12, rtol=0)
        return {**ordinary, **fitted, **tnc, "fitted_scale": float(a)}

    before = evaluate(initial)
    control = evaluate(previous)
    np.testing.assert_allclose(control["stress"], prior_stress, atol=1e-12, rtol=0)
    runner = ZADU([{"id": "sn_stress"}], x)
    result = dict(name=name, shape=list(x.shape), steps=200, pca=before, stress=control)
    arrays = dict(rows=rows, labels=labels, pca=initial, stress=previous)
    for mode, factor, lr in (("sn", 1, 0.1), ("large", 10, 0.1), ("large_lr", 10, 1.0)):
        start = perf_counter()
        final, history = runner.optimize(
            init=initial * factor, steps=200, lr=lr, return_history=True
        )
        seconds = perf_counter() - start
        after = evaluate(final)
        curve = np.array(history[KEY])
        np.testing.assert_allclose(
            curve[[0, -1]], [before[KEY], after[KEY]], atol=1e-12, rtol=0
        )
        assert np.isfinite(curve).all() and len(curve) == 201
        np.testing.assert_allclose(curve**2, history["loss"], atol=1e-14, rtol=0)
        result[mode] = dict(
            **after,
            init_factor=factor,
            lr=lr,
            seconds=seconds,
            best_step=int(curve.argmin()),
            gain_percent=100 * (1 - after[KEY] / before[KEY]),
            rms_movement=float(
                np.sqrt(np.mean(np.sum((final / factor - initial) ** 2, axis=1)))
            ),
        )
        arrays[mode] = final
        arrays[mode + "_history"] = curve
        arrays[mode + "_loss"] = history["loss"]
        print(name, mode, after[KEY], f"{seconds:.2f}s", flush=True)
    result.update(profile(runner, initial))
    np.savez_compressed(output / f"{name}.npz", **arrays)
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.baseline.resolve() == args.output.resolve():
        parser.error("Use a separate output directory to preserve the Stress baseline")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.baseline, args.output)


if __name__ == "__main__":
    main()
