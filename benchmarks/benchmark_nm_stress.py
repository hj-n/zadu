"""Cross-score two Kruskal tie policies from the same initial coordinates."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .differentiable_data import DATASETS, dataset
else:
    from differentiable_data import DATASETS, dataset

POLICIES = ("secondary", "primary")
SYNTHETIC = ("grid", "cube")
STEPS = 1000
KEY = "non_metric_stress"


def inputs(name, baseline):
    if name in SYNTHETIC:
        # Distinct lengths remain ordered on the slightly stretched grid.
        if name == "grid":
            x = np.indices((12, 12)).reshape(2, -1).T.astype(float)
            y = x * [1.002, 1.0]
        else:
            x = np.indices((6, 6, 6)).reshape(3, -1).T.astype(float)
            rotation, _ = np.linalg.qr(
                np.random.default_rng(42).standard_normal((3, 3))
            )
            y = x @ rotation[:, :2]
        return x, x[:, 0].astype(int), np.arange(len(x)), y
    x, labels, rows = dataset(name, baseline / "raw", False)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        initial = saved["pca"]
    return x, labels, rows, initial


def run(name, baseline, output):
    x, labels, rows, initial = inputs(name, baseline)
    print(name, "starting", flush=True)
    specs = [make_spec("nm_stress", ties=t) for t in POLICIES]
    evaluator = ZADU(
        [
            *specs,
            make_spec("stress"),
            make_spec("sn_stress"),
            make_spec("srho"),
            make_spec("tnc", k=10),
        ],
        x,
    )

    def evaluate(y):
        secondary, primary, stress, sn, rho, tnc = evaluator.measure(y)
        assert primary[KEY] <= secondary[KEY] + 1e-12
        return dict(
            secondary=secondary[KEY], primary=primary[KEY], **stress, **sn, **rho, **tnc
        )

    initial_scores = evaluate(initial)
    order = evaluator._resource_cache.original_pair_order()
    counts = np.diff(
        np.r_[0, np.flatnonzero(np.diff(order.sorted_ranks)) + 1, len(order.indices)]
    )
    info = dict(
        name=name,
        shape=list(x.shape),
        pairs=len(order.indices),
        pairs_in_ties=int(counts[counts > 1].sum()),
        steps=STEPS,
        lr=0.1,
        torch_version=torch.__version__,
        threads=torch.get_num_threads(),
        initial=initial_scores,
    )
    for spec, tie in zip(specs, POLICIES, strict=True):
        runner = ZADU([spec], x)
        start = perf_counter()
        final, h = runner.optimize(
            init=initial, steps=STEPS, lr=0.1, return_history=True
        )
        seconds = perf_counter() - start
        curve = np.array(h[KEY])
        np.testing.assert_array_equal(curve, np.sqrt(h["loss"]))
        assert len(curve) == STEPS + 1 and np.isfinite(curve).all()
        scores = evaluate(final)
        np.testing.assert_allclose(
            curve[[0, -1]], [initial_scores[tie], scores[tie]], atol=1e-12, rtol=0
        )
        info[tie] = dict(
            **scores,
            seconds=seconds,
            best_step=int(curve.argmin()),
            rms_movement=float(np.sqrt(np.square(final - initial).sum(axis=1).mean())),
        )
        np.savez_compressed(
            output / f"{name}-{tie}.npz",
            rows=rows,
            labels=labels,
            initial=initial,
            final=final,
            history=curve,
            loss=h["loss"],
        )
        (output / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
        print(name, tie, curve[[0, 200, -1]], round(seconds, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Stress outputs including raw cache",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS + SYNTHETIC,
        default=DATASETS + SYNTHETIC,
    )
    args = parser.parse_args()
    if args.output.resolve() == args.baseline.resolve():
        parser.error("Use a separate output directory to preserve the controls")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.baseline, args.output)


if __name__ == "__main__":
    main()
