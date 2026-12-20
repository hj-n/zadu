"""Cross-evaluate all three fixed-label IVM objectives from identical PCA starts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_ch import scatter
    from .benchmark_silhouette import STEPS, within_class_overlap
    from .benchmark_sn_stress import profile
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_ch import scatter
    from benchmark_silhouette import STEPS, within_class_overlap
    from benchmark_sn_stress import profile
    from differentiable_data import DATASETS, dataset

KEY = "davies_bouldin"


def run(name, baseline, ch, output):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, baseline / "raw", False)
    with (
        np.load(baseline / f"{name}.npz") as saved,
        np.load(ch / f"{name}.npz") as previous,
    ):
        for data in (saved, previous):
            np.testing.assert_array_equal(rows, data["rows"])
            np.testing.assert_array_equal(labels, data["labels"])
        initial = saved["pca"]
        np.testing.assert_array_equal(initial, previous["pca"])
        layouts = {k: previous[k] for k in ("pca", "silhouette", "ch")}

    spec = make_spec("ivm", measure=KEY, p=2, q=1)
    runner = ZADU([spec], x)
    evaluator = ZADU(
        [
            spec,
            make_spec("ivm", measure="calinski_harabasz"),
            make_spec("ivm"),
            make_spec("tnc", k=10),
        ],
        x,
    )
    start = perf_counter()
    final, h = runner.optimize(
        init=initial, label=labels, steps=STEPS, lr=0.1, return_history=True
    )
    seconds = perf_counter() - start
    curve = np.asarray(h[KEY])
    assert len(curve) == STEPS + 1 and np.isfinite(curve).all()
    np.testing.assert_array_equal(curve, h["loss"])
    layouts["db"] = final
    stages = {}
    for stage, y in layouts.items():
        db, ch_score, sil, tnc = evaluator.measure(y, label=labels)
        stages[stage] = {**db, **ch_score, **sil, **tnc, **scatter(y, labels)}
        if stage != "pca":
            overlap = within_class_overlap(x, labels, initial, y)
            stages["pca"]["retention"] = overlap["pca"]
            stages[stage]["retention"] = overlap["final"]
    np.testing.assert_allclose(
        curve[[0, -1]], [stages[s][KEY] for s in ("pca", "db")], atol=1e-12, rtol=0
    )
    result = dict(
        name=name,
        shape=list(x.shape),
        classes=len(np.unique(labels)),
        steps=STEPS,
        lr=0.1,
        p=2,
        q=1,
        seconds=seconds,
        best_step=int(curve.argmin()),
        torch_version=torch.__version__,
        expected_random=overlap["expected_random"],
        **stages,
        rms_movement=float(np.sqrt(np.mean(np.sum((final - initial) ** 2, axis=1)))),
        **profile(runner, initial, label=labels),
    )
    np.savez_compressed(
        output / f"{name}.npz", rows=rows, labels=labels, **layouts, history=curve
    )
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, curve[[0, 200, -1]], f"{seconds:.2f}s", stages["db"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Stress outputs including raw cache",
    )
    parser.add_argument(
        "--ch",
        type=Path,
        required=True,
        help="CH benchmark outputs including Silhouette",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.ch.resolve()):
        parser.error("Use a separate output directory to preserve the controls")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.baseline, args.ch, args.output)


if __name__ == "__main__":
    main()
