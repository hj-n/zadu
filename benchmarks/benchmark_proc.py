"""Refine identical PCA starts and check coverage of fixed original neighbors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec
from zadu.measures.utils.knn import knn

if __package__:
    from .benchmark_sn_stress import profile
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_sn_stress import profile
    from differentiable_data import DATASETS, dataset

KEY = "procrustes"
STEPS = 1000
WIDTHS = (5, 10, 20, 50)


def overlap(original, projection):
    hits = (original[:, :, None] == projection[:, None, :]).any(axis=2)
    return float(hits.mean())


def run(name, baseline, output, widths):
    x, labels, rows = dataset(name, baseline / "raw", False)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        initial = saved["pca"]
    evaluator = ZADU([make_spec("tnc", k=10)], x)
    pca_tnc = evaluator.measure(initial)[0]
    neighbors = knn(x, max(10, max(widths)))

    def evaluate(y, runner, k, tnc):
        projected = knn(y, max(k, 10))
        return {
            **runner.measure(y)[0],
            **tnc,
            "overlap10": overlap(neighbors[:, :10], projected[:, :10]),
            "overlap_k": overlap(neighbors[:, :k], projected[:, :k]),
        }

    for k in widths:
        print(name, k, "starting", flush=True)
        start = perf_counter()
        runner = ZADU([make_spec("proc", k=k)], x)
        np.testing.assert_array_equal(runner.orig_knn_indices, neighbors[:, :k])
        counts = np.bincount(neighbors[:, :k].ravel(), minlength=len(x))
        inactive = counts == 0
        y = torch.tensor(initial, requires_grad=True)
        runner.loss(y).backward()
        assert torch.all(y.grad[inactive] == 0)
        setup = perf_counter() - start
        start = perf_counter()
        final, h = runner.optimize(
            init=initial, steps=STEPS, lr=0.1, return_history=True
        )
        seconds = perf_counter() - start
        curve = np.asarray(h[KEY])
        assert len(curve) == STEPS + 1 and np.isfinite(curve).all()
        np.testing.assert_array_equal(curve, h["loss"])
        np.testing.assert_array_equal(final[inactive], initial[inactive])
        pca = evaluate(initial, runner, k, pca_tnc)
        optimized = evaluate(final, runner, k, evaluator.measure(final)[0])
        np.testing.assert_allclose(
            curve[[0, -1]], [pca[KEY], optimized[KEY]], rtol=0, atol=1e-12
        )
        info = dict(
            name=name,
            shape=list(x.shape),
            k=k,
            steps=STEPS,
            lr=0.1,
            torch_version=torch.__version__,
            setup_seconds=setup,
            seconds=seconds,
            uncovered=int(inactive.sum()),
            uncovered_fraction=inactive.mean(),
            moved=int(np.any(final != initial, axis=1).sum()),
            pca=pca,
            final=optimized,
            gain=1 - optimized[KEY] / pca[KEY],
            best_step=int(curve.argmin()),
            **profile(runner, initial),
        )
        path = output / f"{name}-{k}"
        np.savez_compressed(
            path.with_suffix(".npz"),
            rows=rows,
            labels=labels,
            pca=initial,
            final=final,
            history=curve,
            counts=counts,
        )
        path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(
            name,
            k,
            "excluded",
            info["uncovered"],
            "scores",
            curve[[0, -1]],
            "seconds",
            round(seconds, 2),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Stress outputs including raw cache",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS)
    args = parser.parse_args()
    if args.output.resolve() == args.baseline.resolve():
        parser.error("Use a separate output directory to preserve the controls")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.baseline, args.output, args.widths)


if __name__ == "__main__":
    main()
