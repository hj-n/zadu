"""Reproduce the four real-data Stress refinements. Downloads are opt-in."""

import argparse
import gzip
import hashlib
import json
import platform
import struct
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import sklearn
import torch
from scipy.spatial.distance import pdist
from sklearn.datasets import load_iris, load_svmlight_file
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from zadu import ZADU

FILES = {
    "fashion": (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    ),
    "mnist": (
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
    "usps": (
        "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/",
        "a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e",
    ),
}


def source(directory, name, filename, digest, download):
    path = directory / (filename if name == "usps" else f"{name}-{filename}")
    if not path.exists() and download:
        with urlopen(FILES[name][0] + filename, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Download checksum failed for {path}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Cached checksum failed for {path}")
    return path


def sample(labels, n=2000):
    """Proportional allocation by largest remainder, without replacement."""
    groups, counts = np.unique(labels, return_counts=True)
    target = n * counts / len(labels)
    sizes = np.floor(target).astype(int)
    sizes[np.argsort(sizes - target, kind="stable")[: n - sizes.sum()]] += 1
    rng = np.random.default_rng(42)
    rows = np.concatenate(
        [
            rng.choice(np.flatnonzero(labels == label), size=size, replace=False)
            for label, size in zip(groups, sizes, strict=True)
        ]
    )
    assert len(np.unique(rows)) == n
    return np.sort(rows)


def dataset(name, directory, download):
    if name == "iris":
        x, labels = load_iris(return_X_y=True)
        return x, labels, np.arange(len(x))
    if name == "usps":
        path = source(directory, name, "usps.t.bz2", FILES[name][1], download)
        x, labels = load_svmlight_file(str(path))
        rows = sample(labels)
        return (x[rows].toarray() + 1) / 2, labels[rows].astype(int), rows
    _, images_hash, labels_hash = FILES[name]
    images = source(directory, name, "t10k-images-idx3-ubyte.gz", images_hash, download)
    labels = source(directory, name, "t10k-labels-idx1-ubyte.gz", labels_hash, download)
    pixels = gzip.decompress(images.read_bytes())
    targets = gzip.decompress(labels.read_bytes())
    assert struct.unpack(">4I", pixels[:16]) == (2051, 10000, 28, 28)
    assert struct.unpack(">2I", targets[:8]) == (2049, 10000)
    x = np.frombuffer(pixels, dtype=np.uint8, offset=16).reshape(10000, 784)
    labels = np.frombuffer(targets, dtype=np.uint8, offset=8)
    rows = sample(labels)
    return x[rows] / 255.0, labels[rows], rows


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
    args = parser.parse_args()
    (args.output / "raw").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in ("fashion", "mnist", "usps", "iris"):
            run(name, args.output, args.download)


if __name__ == "__main__":
    main()
