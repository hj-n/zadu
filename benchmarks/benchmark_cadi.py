"""Refine PCA and evaluate CADI on disjoint triplets with fixed class labels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from zadu import ZADU, make_spec
from zadu._cadi_loss import _sample
from zadu.kernels.cadi import layout

if __package__:
    from .benchmark_silhouette import STEPS, within_class_overlap
    from .differentiable_data import DATASETS, dataset
else:
    from benchmark_silhouette import STEPS, within_class_overlap
    from differentiable_data import DATASETS, dataset

KEY = "class_angular_distortion_index"


def codes(triples, n):
    i, j, k = triples.T
    return (i * n + np.minimum(j, k)) * n + np.maximum(j, k)


def heldout(labels, train):
    """Uniform rejection from ordered row triples, excluding both training orders."""
    n = len(labels)
    seen = np.unique(codes(train, n))
    if len(seen) == layout(labels)[-1][-1]:
        raise ValueError("No unseen CADI triple remains")
    rng = np.random.default_rng(43)
    batches = []
    remaining = len(train)
    while remaining > 0:
        t = rng.integers(n, size=(100000, 3))
        i, j, k = t.T
        t = t[(j != k) & (labels[i] != labels[j]) & (labels[j] == labels[k])]
        t = t[~np.isin(codes(t, n), seen)][:remaining]
        batches.append(t)
        remaining -= len(t)
    test = np.vstack(batches)
    assert not np.intersect1d(seen, codes(test, n)).size
    return test


def cosines(z, triples):
    values = []
    for pos in range(0, len(triples), 512):
        i, j, k = triples[pos : pos + 512].T
        a, b = z[j] - z[i], z[k] - z[i]
        ab = np.einsum("ij,ij->i", a, b)
        norms = np.sqrt(np.einsum("ij,ij->i", a, a) * np.einsum("ij,ij->i", b, b))
        values.append(np.divide(ab, norms, out=np.ones_like(ab), where=norms > 0))
    return np.concatenate(values)


def _squared_distances(x):
    dot = x @ x.T
    diag = dot.diagonal()
    dist = diag[:, None] + diag[None, :] - 2 * dot
    # Repair short pairs before applying the cosine law.
    np.fill_diagonal(dist, 0)
    for i, j in zip(*np.where(dist <= 1e-10 * diag.max()), strict=True):
        if i != j:
            dist[i, j] = np.square(x[i] - x[j]).sum()
    return dist


def full_score(x, y, labels):
    """Check all eligible triples via edge lengths on the bounded benchmark data."""
    distances = [_squared_distances(z) for z in (x, y)]
    total, count = 0.0, 0
    for group in np.unique(labels):
        members = np.flatnonzero(labels == group)
        outside = np.flatnonzero(labels != group)
        j, k = np.triu_indices(len(members), 1)
        batch = max(1, min(128, 4000000 // max(1, len(j))))
        for start in range(0, len(outside), batch):
            anchors = outside[start : start + batch]
            cosines = []
            for d in distances:
                lengths = d[np.ix_(anchors, members)]
                r, s = lengths[:, j], lengths[:, k]
                num = r + s - d[members[j], members[k]]
                den = 2 * np.sqrt(r * s)
                cos = np.divide(num, den, out=np.ones_like(num), where=den > 0)
                cosines.append(np.clip(cos, -1, 1))
            total += np.square(cosines[0] - cosines[1]).sum()
            count += cosines[0].size
    assert count == layout(labels)[-1][-1]
    return total / (4 * count)


def run(name, baseline, db, output, full):
    print(name, "starting", flush=True)
    x, labels, rows = dataset(name, baseline / "raw", False)
    with (
        np.load(baseline / f"{name}.npz") as saved,
        np.load(db / f"{name}.npz") as prev,
    ):
        for data in (saved, prev):
            np.testing.assert_array_equal(rows, data["rows"])
            np.testing.assert_array_equal(labels, data["labels"])
        initial = saved["pca"]
        np.testing.assert_array_equal(initial, prev["pca"])
        layouts = {k: prev[k] for k in ("pca", "silhouette", "ch", "db")}
    runner = ZADU([make_spec("cadi", random_seed=42)], x)
    start = perf_counter()
    final, h = runner.optimize(
        init=initial, label=labels, steps=STEPS, lr=0.1, return_history=True
    )
    seconds = perf_counter() - start
    curve = np.asarray(h[KEY])
    assert len(curve) == STEPS + 1 and np.isfinite(curve).all()
    np.testing.assert_array_equal(curve, h["loss"])
    layouts["cadi"] = final
    print(name, "optimized", seconds, curve[[0, 200, -1]], flush=True)
    train, target = _sample(
        x, layout(labels), np.random.default_rng(42), 40 * len(x), False
    )
    train = train.T
    test = heldout(labels, train)
    truth = cosines(x, test)
    evaluator = ZADU(
        [
            make_spec("tnc", k=10),
            make_spec("ivm"),
            make_spec("ivm", measure="calinski_harabasz"),
            make_spec("ivm", measure="davies_bouldin"),
        ],
        x,
    )
    stages = {}
    for key, y in layouts.items():
        tnc, sil, ch, davies = evaluator.measure(y, label=labels)
        overlap = within_class_overlap(x, labels, initial, y)
        stages[key] = dict(
            train=np.mean((cosines(y, train) - target) ** 2) / 4,
            heldout=np.mean((cosines(y, test) - truth) ** 2) / 4,
            retention=overlap["final"],
            **tnc,
            **sil,
            **ch,
            **davies,
        )
    for key, idx in (("pca", 0), ("cadi", -1)):
        if full:
            stages[key]["full"] = full_score(x, layouts[key], labels)
        value = runner.measure(layouts[key], label=labels)[0][KEY]
        np.testing.assert_allclose(
            [stages[key]["train"], value], curve[idx], rtol=0, atol=1e-12
        )
    result = dict(
        name=name,
        shape=list(x.shape),
        classes=len(np.unique(labels)),
        steps=STEPS,
        lr=0.1,
        seconds=seconds,
        torch_version=torch.__version__,
        draws=len(train),
        unique_train=len(np.unique(codes(train, len(x)))),
        unique_test=len(np.unique(codes(test, len(x)))),
        best_step=int(curve.argmin()),
        **stages,
    )
    np.savez_compressed(
        output / f"{name}.npz",
        rows=rows,
        labels=labels,
        **layouts,
        history=curve,
        train=train,
        test=test,
    )
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        name,
        "held out",
        stages["pca"]["heldout"],
        stages["cadi"]["heldout"],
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
    parser.add_argument(
        "--db",
        type=Path,
        required=True,
        help="DB benchmark including Silhouette and CH",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also enumerate all eligible triples at both endpoints",
    )
    args = parser.parse_args()
    if args.output.resolve() in (args.baseline.resolve(), args.db.resolve()):
        parser.error("Use a separate output directory to preserve the controls")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.datasets:
            run(name, args.baseline, args.db, args.output, args.full)


if __name__ == "__main__":
    main()
