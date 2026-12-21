"""Reproduce the real-data Stress refinements. Downloads are opt-in."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import torch
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from zadu import ZADU

if __package__:
    from .differentiable_data import DATASETS, dataset
else:
    from differentiable_data import DATASETS, dataset


def run(name, directory, download):
    x, labels, rows = dataset(name, directory / "raw", download)
    print(f"{name} {x.shape} starting", flush=True)
    pca = PCA(n_components=2, svd_solver="full").fit_transform(x)
    u, v = pdist(x), pdist(pca)
    factor = float((u @ v) / (v @ v))
    runner = ZADU([{"id": "stress"}], x)
    start = perf_counter()
    final, history = runner.optimize(init="pca", steps=200, lr=0.1, return_history=True)
    elapsed = perf_counter() - start
    evaluator = ZADU([{"id": "stress"}, {"id": "tnc", "params": {"k": 10}}], x)

    def evaluate(y):
        stress, tnc = evaluator.measure(y)
        independent = np.linalg.norm(u - pdist(y)) / np.linalg.norm(u)
        np.testing.assert_allclose(stress["stress"], independent, atol=1e-12, rtol=0)
        return {**stress, **tnc}

    before, scaled, after = map(evaluate, [pca, pca * factor, final])
    np.testing.assert_allclose(
        [history["stress"][0], history["stress"][-1]],
        [before["stress"], after["stress"]],
        atol=1e-12,
        rtol=0,
    )
    assert len(history["loss"]) == 201 and np.isfinite(history["loss"]).all()
    result = dict(
        name=name,
        shape=list(x.shape),
        seed=42,
        steps=200,
        lr=0.1,
        pca=before,
        factor=factor,
        scale_only=scaled,
        final=after,
        gain_percent=100 * (1 - after["stress"] / before["stress"]),
        gain_over_scale_percent=100 * (1 - after["stress"] / scaled["stress"]),
        rms_movement=float(np.sqrt(np.mean(np.sum((final - pca) ** 2, axis=1)))),
        best_step=int(np.argmin(history["loss"])),
        seconds=elapsed,
        versions=dict(
            torch=str(torch.__version__),
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            machine=platform.machine(),
        ),
    )
    np.savez_compressed(
        directory / f"{name}.npz",
        rows=rows,
        labels=labels,
        pca=pca,
        scale_only=pca * factor,
        final=final,
        **history,
    )
    (directory / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    (args.output / "raw").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.output, args.download)


if __name__ == "__main__":
    main()
