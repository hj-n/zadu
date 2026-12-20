"""Refine identical PCA coordinates at three masses, then cross-score all layouts."""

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

MASSES = (0.01, 0.1, 0.5)
KEY = "distance_to_measure"
STEPS = 1000


def run(name, raw, baseline, output):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, raw, False)
    with np.load(baseline / f"{name}.npz") as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(labels, saved["labels"])
        arrays = dict(
            rows=rows, labels=labels, pca=saved["pca"], topoae=saved["topoae"]
        )
    specs = [make_spec("dtm", method="chazal", mass=m) for m in MASSES]
    evaluator = ZADU([*specs, make_spec("dtm"), make_spec("tnc", k=10)], x)

    def evaluate(y):
        scores = evaluator.measure(y)
        values = {str(m): s[KEY] for m, s in zip(MASSES, scores[:-2], strict=True)}
        for m in MASSES:
            assert 0 <= values[str(m)] <= np.sqrt(1 - 1 / (len(x) * m)) + 1e-14
        return dict(chazal=values, topoae=scores[-2][KEY], **scores[-1])

    initial = arrays["pca"]
    result = dict(
        name=name,
        shape=list(x.shape),
        steps=STEPS,
        lr=0.1,
        torch_version=torch.__version__,
        pca=evaluate(initial),
        topoae=evaluate(arrays["topoae"]),
    )
    for m, spec in zip(MASSES, specs, strict=True):
        key = str(m)
        runner = ZADU([spec], x)
        start = perf_counter()
        final, h = runner.optimize(
            init=initial, steps=STEPS, lr=0.1, return_history=True
        )
        seconds = perf_counter() - start
        curve = np.asarray(h[KEY])
        np.testing.assert_array_equal(curve, h["loss"])
        assert len(curve) == STEPS + 1 and np.isfinite(curve).all()
        scores = evaluate(final)
        np.testing.assert_allclose(
            curve[[0, -1]],
            [result["pca"]["chazal"][key], scores["chazal"][key]],
            atol=1e-12,
            rtol=0,
        )
        arrays[key] = final
        arrays[f"history_{key}"] = curve
        result[key] = dict(
            **scores,
            seconds=seconds,
            best_step=int(curve.argmin()),
            rms_movement=float(
                np.sqrt(np.mean(np.sum((final - initial) ** 2, axis=1)))
            ),
        )
        np.savez_compressed(output / f"{name}.npz", **arrays)
        (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, key, curve[[0, 200, -1]], f"{seconds:.2f}s", scores, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, required=True, help="Stress benchmark raw cache"
    )
    parser.add_argument(
        "--baseline", type=Path, required=True, help="TopoAE benchmark output"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.raw.resolve().parent):
        parser.error("Use a separate output directory to preserve the baselines")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.raw, args.baseline, args.output)


if __name__ == "__main__":
    main()
