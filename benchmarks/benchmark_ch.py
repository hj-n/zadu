"""Cross-score PCA, fixed-label Silhouette and Caliński-Harabasz refinement."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_silhouette import STEPS, within_class_overlap
    from .benchmark_sn_stress import profile
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_silhouette import STEPS, within_class_overlap
    from benchmark_sn_stress import profile
    from differentiable_data import DATASETS, dataset

KEY = "calinski_harabasz"


def scatter(y, labels):
    # Independent pair sums avoid rounding almost-coincident class centers.
    total = pdist(y, "sqeuclidean").sum() / len(y)
    within = 0.0
    for label in np.unique(labels):
        group = y[labels == label]
        within += pdist(group, "sqeuclidean").sum() / len(group)
    return dict(
        within_variance=within / len(y),
        total_variance=total / len(y),
        within_fraction=within / total,
        distinct=len(np.unique(y, axis=0)),
    )


def run(name, baseline, silhouette, output):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, baseline / "raw", False)
    with (
        np.load(baseline / f"{name}.npz") as saved,
        np.load(silhouette / f"{name}.npz") as previous,
    ):
        for data in (saved, previous):
            np.testing.assert_array_equal(rows, data["rows"])
            np.testing.assert_array_equal(labels, data["labels"])
        initial = saved["pca"]
        np.testing.assert_array_equal(initial, previous["pca"])
        sil = previous["final"]

    spec = make_spec("ivm", measure=KEY)
    runner = ZADU([spec], x)
    evaluator = ZADU([spec, make_spec("ivm"), make_spec("tnc", k=10)], x)
    classes = len(np.unique(labels))
    factor = (len(x) - classes) / (classes - 1)

    def evaluate(y):
        ch, s, tnc = evaluator.measure(y, label=labels)
        stats = scatter(y, labels)
        np.testing.assert_allclose(
            stats["within_fraction"], factor / (factor + ch[KEY]), rtol=1e-12, atol=0
        )
        return {**ch, **s, **tnc, **stats}

    start = perf_counter()
    final, h = runner.optimize(
        init=initial, label=labels, steps=STEPS, lr=0.1, return_history=True
    )
    seconds = perf_counter() - start
    curve, loss = np.asarray(h[KEY]), np.asarray(h["loss"])
    assert len(curve) == STEPS + 1 and np.isfinite(curve).all()
    np.testing.assert_allclose(loss, factor / (factor + curve), rtol=1e-12, atol=0)
    stages = {
        "pca": evaluate(initial),
        "silhouette": evaluate(sil),
        "ch": evaluate(final),
    }
    np.testing.assert_allclose(
        curve[[0, -1]], [stages[s][KEY] for s in ("pca", "ch")], atol=0, rtol=1e-12
    )
    for stage, layout in (("ch", final), ("silhouette", sil)):
        overlap = within_class_overlap(x, labels, initial, layout)
        stages["pca"]["retention"] = overlap["pca"]
        stages[stage]["retention"] = overlap["final"]
    result = dict(
        name=name,
        shape=list(x.shape),
        classes=classes,
        steps=STEPS,
        lr=0.1,
        seconds=seconds,
        best_step=int(curve.argmax()),
        torch_version=torch.__version__,
        expected_random=overlap["expected_random"],
        **stages,
        rms_movement=float(np.sqrt(np.mean(np.sum((final - initial) ** 2, axis=1)))),
        **profile(runner, initial, label=labels),
    )
    np.savez_compressed(
        output / f"{name}.npz",
        rows=rows,
        labels=labels,
        pca=initial,
        silhouette=sil,
        ch=final,
        history=curve,
        loss=loss,
    )
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, curve[[0, 200, -1]], f"{seconds:.2f}s", stages["ch"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Stress outputs including raw cache",
    )
    parser.add_argument(
        "--silhouette", type=Path, required=True, help="Silhouette benchmark outputs"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.silhouette.resolve()):
        parser.error("Use a separate output directory to preserve the controls")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.baseline, args.silhouette, args.output)


if __name__ == "__main__":
    main()
