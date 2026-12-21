"""Train both Label T&C directions from PCA and a matched DSC-trained start."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec

if __package__:
    from .benchmark_tnc import DATASETS, DIRECTIONS, STEPS, TEMPERATURES, K, peak_mib
else:
    from benchmark_tnc import DATASETS, DIRECTIONS, STEPS, TEMPERATURES, K, peak_mib


def run(name, baseline, output):
    with np.load(baseline / f"{name}.npz") as data:
        x, labels, rows, pca = (data[key] for key in ("x", "labels", "rows", "initial"))
    with np.load(baseline / f"{name}-dsc-0.10.npz") as data:
        separated = data["final"]
    np.savez_compressed(
        output / f"{name}.npz",
        x=x,
        labels=labels,
        rows=rows,
        pca=pca,
        separated=separated,
    )
    pair_specs = [make_spec("l_tnc", cvm=cvm) for cvm in ("dsc", "ch_a")]
    trainers = [ZADU([spec], x) for spec in pair_specs]
    evaluator = ZADU(
        [
            *pair_specs,
            make_spec("dsc"),
            make_spec("nh", k=K, tie_method="index"),
            make_spec("tnc", k=K, tie_method="expected"),
            make_spec("lcmc", k=K, tie_method="index"),
        ],
        x,
    )

    def evaluate(y):
        dsc, ch, *others = evaluator.measure(y, label=labels)
        return dict(
            dsc=dsc, ch_a=ch, **{k: v for item in others for k, v in item.items()}
        )

    starts = {"pca": pca, "separated": separated}
    before = {key: evaluate(y) for key, y in starts.items()}
    for cvm, trainer in zip(("dsc", "ch_a"), trainers, strict=True):
        for tau in TEMPERATURES if cvm == "dsc" else (None,):
            for start, y in starts.items():
                lr = 0.03 * float(y.std())
                for direction in DIRECTIONS:
                    tag = f"{name}-{start}-{cvm}-{direction}"
                    if tau is not None:
                        tag += f"-{tau:.2f}"
                    opts = dict(label=labels, objective=direction, temperature=tau)
                    v = torch.tensor(y, dtype=torch.float64, requires_grad=True)
                    loss = trainer.loss(v, **opts)
                    loss.backward()
                    assert torch.isfinite(v.grad).all()
                    begin = perf_counter()
                    final, h = trainer.optimize(
                        init=y, steps=STEPS, lr=lr, return_history=True, **opts
                    )
                    elapsed = perf_counter() - begin
                    assert np.isfinite(final).all()
                    for values in h.values():
                        assert len(values) == STEPS + 1 and np.isfinite(values).all()
                    prefix = "soft_label_" if tau is not None else "label_"
                    component = [
                        h[prefix + k]
                        for k in DIRECTIONS[:2]
                        if direction in (k, "mean")
                    ]
                    np.testing.assert_allclose(
                        h["loss"], 1 - np.mean(component, axis=0), atol=1e-14
                    )
                    np.testing.assert_allclose(h["loss"][0], loss.item(), atol=1e-14)
                    end = evaluate(final)
                    if cvm == "ch_a":
                        for k in DIRECTIONS[:2]:
                            np.testing.assert_allclose(
                                [h[prefix + k][i] for i in [0, -1]],
                                [s[cvm][prefix + k] for s in (before[start], end)],
                                rtol=0,
                                atol=1e-10,
                            )
                    record = dict(
                        dataset=name,
                        n=len(x),
                        start=start,
                        cvm=cvm,
                        objective=direction,
                        temperature=tau,
                        steps=STEPS,
                        lr=lr,
                        initial=before[start],
                        final=end,
                        loss_initial=h["loss"][0],
                        loss_final=h["loss"][-1],
                        grad_norm=v.grad.norm().item(),
                        seconds=elapsed,
                        process_peak_mib=peak_mib(),
                        torch_version=torch.__version__,
                        threads=torch.get_num_threads(),
                    )
                    np.savez_compressed(output / f"{tag}.npz", final=final, **h)
                    (output / f"{tag}.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                    print(tag, round(elapsed, 3), end[cvm], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", type=Path, help="Directory from benchmark_tnc.py --metric dsc"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=DATASETS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in (args.dataset,) if args.dataset else DATASETS:
            run(name, args.baseline, args.output)
