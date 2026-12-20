"""Compare fixed-scale KL training with exact scikit-learn t-SNE from the same PCA."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import torch
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_sn_stress import profile
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_sn_stress import profile
    from differentiable_data import DATASETS, dataset

KEY = "kl_divergence"
STEPS = 1000
PERPLEXITY = 30
CONTROLS = ("pca", "stress", "sn", "pr")


def compare(x, initial, path):
    estimator = TSNE(
        init=initial.copy(),
        method="exact",
        perplexity=PERPLEXITY,
        max_iter=STEPS,
        early_exaggeration=12,
        learning_rate="auto",
        random_state=42,
    )
    start = perf_counter()
    final = estimator.fit_transform(x)
    seconds = perf_counter() - start
    assert np.isfinite(final).all()
    np.savez_compressed(
        path,
        y=final,
        initial=initial,
        iterations=estimator.n_iter_ + 1,
        seconds=seconds,
        lr=estimator.learning_rate_,
        internal=estimator.kl_divergence_,
        version=sklearn.__version__,
    )
    print(
        path.stem,
        "scikit-learn",
        estimator.kl_divergence_,
        f"{seconds:.2f}s",
        flush=True,
    )


def run(name, raw, baseline, output, phase):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, raw, False)
    arrays = dict(rows=rows, labels=labels)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        for stage in CONTROLS:
            arrays[stage] = saved[stage]
    initial = arrays["pca"]
    path = output / f"{name}-sklearn.npz"
    if phase != "zadu":
        compare(x, initial, path)
    if phase == "sklearn":
        return
    with np.load(path) as saved:
        np.testing.assert_array_equal(initial, saved["initial"])
        arrays["sklearn"] = saved["y"]
        control = {k: saved[k].item() for k in saved.files if k not in ("initial", "y")}
    spec = make_spec("kl_div", method="tsne", perplexity=PERPLEXITY, scale="none")
    start = perf_counter()
    runner = ZADU([spec], x)
    prepare = perf_counter() - start
    start = perf_counter()
    final, history = runner.optimize(
        init=initial, steps=STEPS, lr=0.1, return_history=True
    )
    seconds = perf_counter() - start
    arrays["zadu"] = final
    curve = arrays["history"] = np.asarray(history[KEY])
    assert np.isfinite(curve).all() and len(curve) == STEPS + 1
    np.testing.assert_array_equal(curve, history["loss"])
    print(name, "Adam", curve[[0, 200, -1]], f"{seconds:.2f}s", flush=True)
    result = dict(
        name=name,
        shape=list(x.shape),
        steps=STEPS,
        perplexity=PERPLEXITY,
        torch_version=torch.__version__,
        prepare_seconds=prepare,
    )
    evaluator = ZADU(
        [
            spec,
            make_spec("tnc", k=10),
            make_spec("pr"),
            make_spec("stress"),
            make_spec("sn_stress"),
        ],
        x,
    )
    for stage in (*CONTROLS, "zadu", "sklearn"):
        scores = evaluator.measure(arrays[stage])
        result[stage] = {k: v for row in scores for k, v in row.items()}
        assert np.isfinite(list(result[stage].values())).all()
    np.testing.assert_allclose(
        curve[[0, -1]], [result["pca"][KEY], result["zadu"][KEY]], atol=1e-12, rtol=0
    )
    result["sklearn"].update(control)
    result["zadu"].update(
        lr=0.1,
        seconds=seconds,
        best_step=int(curve.argmin()),
        step200=float(curve[200]),
        rms_movement=float(np.sqrt(np.mean(np.sum((final - initial) ** 2, axis=1)))),
    )
    result.update(profile(runner, initial))
    np.savez_compressed(output / f"{name}.npz", **arrays)
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, "rescored", result["zadu"][KEY], result["sklearn"][KEY], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", required=True, type=Path, help="Stress benchmark raw cache"
    )
    parser.add_argument(
        "--baseline", required=True, type=Path, help="Pearson benchmark output"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--phase", choices=("all", "sklearn", "zadu"), default="all")
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.raw.resolve().parent):
        parser.error("Use a separate output directory to preserve the baselines")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.raw, args.baseline, args.output, args.phase)


if __name__ == "__main__":
    main()
