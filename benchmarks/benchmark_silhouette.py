"""Refine the saved PCA with fixed labels and measure within-class contraction."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_sn_stress import profile
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_sn_stress import profile
    from differentiable_data import DATASETS, dataset

STEPS = 1000
KEY = "silhouette"


def scatter(y, labels):
    """Report mean squared radius about class centers and its share of total."""
    within = 0.0
    for label in np.unique(labels):
        group = y[labels == label]
        within += np.square(group - group.mean(axis=0)).sum()
    total = np.square(y - y.mean(axis=0)).sum()
    return dict(
        within_variance=within / len(y),
        total_variance=total / len(y),
        within_fraction=within / total,
    )


def within_class_overlap(x, labels, initial, final, k=10):
    """Sample-weighted fraction of original same-class neighbors retained."""

    def neighbors(points):
        distances = cdist(points, points)
        np.fill_diagonal(distances, np.inf)
        return np.argsort(distances, axis=1, kind="stable")[:, :k]

    hits = np.zeros(2)
    chance = 0.0
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        if len(ids) <= k:
            raise ValueError("Every benchmark class must have more than k rows")
        original = neighbors(x[ids])
        for i, layout in enumerate((initial, final)):
            projected = neighbors(layout[ids])
            hits[i] += np.count_nonzero(original[:, :, None] == projected[:, None, :])
        chance += len(ids) * k / (len(ids) - 1)
    pca, optimized = hits / (k * len(x))
    return dict(k=k, pca=pca, final=optimized, expected_random=chance / len(x))


def run(name, baseline, output):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, baseline / "raw", False)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        initial = saved["pca"]
    spec = make_spec("ivm", measure=KEY)
    runner = ZADU([spec], x)
    evaluator = ZADU([spec, make_spec("tnc", k=10)], x)

    def evaluate(y):
        score, tnc = evaluator.measure(y, label=labels)
        return {**score, **tnc, **scatter(y, labels)}

    before = evaluate(initial)
    start = perf_counter()
    final, h = runner.optimize(
        init=initial, label=labels, steps=STEPS, lr=0.1, return_history=True
    )
    seconds = perf_counter() - start
    after = evaluate(final)
    curve = np.asarray(h[KEY])
    assert len(curve) == STEPS + 1 and np.isfinite(curve).all()
    np.testing.assert_array_equal(curve, 1 - np.asarray(h["loss"]))
    np.testing.assert_allclose(
        curve[[0, -1]], [before[KEY], after[KEY]], atol=1e-12, rtol=0
    )
    result = dict(
        name=name,
        shape=list(x.shape),
        classes=len(np.unique(labels)),
        steps=STEPS,
        lr=0.1,
        seconds=seconds,
        best_step=int(curve.argmax()),
        torch_version=torch.__version__,
        within_class_overlap=within_class_overlap(x, labels, initial, final),
        pca=before,
        final=after,
        rms_movement=float(np.sqrt(np.mean(np.sum((final - initial) ** 2, axis=1)))),
        **profile(runner, initial, label=labels),
    )
    np.savez_compressed(
        output / f"{name}.npz",
        rows=rows,
        labels=labels,
        pca=initial,
        final=final,
        history=curve,
        loss=h["loss"],
    )
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, curve[[0, 200, -1]], f"{seconds:.2f}s", after, flush=True)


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
    args = parser.parse_args()
    if args.output.resolve() == args.baseline.resolve():
        parser.error("Use a separate output directory to preserve the PCA files")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.baseline, args.output)


if __name__ == "__main__":
    main()
