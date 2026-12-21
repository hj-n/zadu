"""Refine PCA and random starts with squared Topographic Product."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_tnc import DATASETS, STEPS, K, inputs, peak_mib
else:
    from benchmark_tnc import DATASETS, STEPS, K, inputs, peak_mib


def run(name, baseline, output):
    x, labels, rows, pca = inputs(name, baseline)
    if name == "iris":
        # Rows 101 and 142 coincide. Keep the first and the same PCA axes.
        first = np.sort(np.unique(x, axis=0, return_index=True)[1])
        x, labels, rows, pca = (a[first] for a in (x, labels, rows, pca))
    random = np.random.default_rng(42).standard_normal(pca.shape)
    starts = {"pca": pca, "random": random}
    np.savez_compressed(output / f"{name}.npz", x=x, labels=labels, rows=rows, **starts)
    evaluator = ZADU(
        [
            make_spec("tnc", k=K, tie_method="expected"),
            make_spec("lcmc", k=K, tie_method="index"),
        ],
        x,
    )

    def evaluate(y):
        return {
            key: value
            for scores in evaluator.measure(y)
            for key, value in scores.items()
        }

    before = {key: evaluate(y) for key, y in starts.items()}
    for k in (5, 10, 20, None):
        runner = ZADU([make_spec("topo", k=k, ties="index")], x)
        for start, y in starts.items():
            tag = f"{name}-{start}-{k or 'full'}"
            lr = 0.03 * float(y.std())
            v = torch.tensor(y, dtype=torch.float64, requires_grad=True)
            initial = runner.measure(y)[0]["topographic_product"]
            loss = runner.loss(v)
            loss.backward()
            assert torch.isfinite(v.grad).all()
            print(tag, "start", initial, flush=True)
            begin = perf_counter()
            final, h = runner.optimize(init=y, steps=STEPS, lr=lr, return_history=True)
            elapsed = perf_counter() - begin
            assert np.isfinite(final).all()
            for values in h.values():
                assert len(values) == STEPS + 1 and np.isfinite(values).all()
            signed = h["topographic_product"]
            end = runner.measure(final)[0]["topographic_product"]
            np.testing.assert_allclose(
                [signed[0], signed[-1]], [initial, end], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(h["loss"], np.square(signed), atol=1e-14)
            np.testing.assert_allclose(loss.item(), h["loss"][0], atol=1e-12)
            record = dict(
                dataset=name,
                n=len(x),
                k=k,
                start=start,
                steps=STEPS,
                lr=lr,
                initial=dict(topographic_product=initial, **before[start]),
                final=dict(topographic_product=end, **evaluate(final)),
                grad_norm=v.grad.norm().item(),
                seconds=elapsed,
                process_peak_mib=peak_mib(),
                torch_version=torch.__version__,
                threads=torch.get_num_threads(),
            )
            np.savez_compressed(output / f"{tag}.npz", final=final, **h)
            (output / f"{tag}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(tag, round(elapsed, 3), end, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=DATASETS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in (args.dataset,) if args.dataset else DATASETS:
            run(name, args.baseline, args.output)
