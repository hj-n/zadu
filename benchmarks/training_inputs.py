"""Freeze real samples and nested synthetic sizes for training benchmarks."""

import hashlib
import json
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .differentiable_data import dataset
else:
    from differentiable_data import dataset

REAL = (
    "iris",
    "wine",
    "seeds",
    "ionosphere",
    "cancer",
    "digits",
    "mnist",
    "fashion",
    "usps",
    "coil20",
)
SIZES = (500, 1000, 2000, 5000, 10000)
SYNTHETIC = tuple(f"synthetic-{n}" for n in SIZES)
UCI = {
    "seeds": (
        "https://archive.ics.uci.edu/static/public/236/seeds.zip",
        "5033bd71b24592fa70d9b3cc5be02332dc6d03d0b27e6655e6d553f39afab323",
    ),
    "ionosphere": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data",
        "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd",
    ),
}


def _uci(name, raw, download):
    url, digest = UCI[name]
    path = raw / url.rsplit("/", 1)[1]
    if download and not path.exists():
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Download checksum failed for {name}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Cached checksum failed for {name}")
    if name == "seeds":
        with ZipFile(path) as archive, archive.open("seeds_dataset.txt") as f:
            a = np.loadtxt(f)
        return a[:, :-1], a[:, -1].astype(int)
    a = np.loadtxt(path, dtype=str, delimiter=",")
    return a[:, :-1].astype(float), np.unique(a[:, -1], return_inverse=True)[1]


def arrays(name, raw, download=False):
    if name in SYNTHETIC:
        # Each prefix has identical features across sizes and balanced labels.
        n = int(name.split("-")[1])
        rng = np.random.default_rng(42)
        labels = np.arange(n) % 10
        x = rng.normal(size=(10, 32))[labels] + rng.normal(size=(n, 32))
    elif name in UCI:
        x, labels = _uci(name, raw, download)
    elif name in {"wine", "cancer", "digits"}:
        loader = {
            "wine": load_wine,
            "cancer": load_breast_cancer,
            "digits": load_digits,
        }[name]
        x, labels = loader(return_X_y=True)
    elif name in REAL:
        x, labels, rows = dataset(name, raw, download)
    else:
        raise ValueError(f"Unknown training dataset {name}")
    if name not in {"iris", "mnist", "fashion", "usps", "coil20"}:
        rows = np.arange(len(x))
    if name in {"wine", "seeds", "ionosphere", "cancer"}:
        x = StandardScaler().fit_transform(x)
    y = PCA(n_components=2, svd_solver="full").fit_transform(x)
    # Keep baseline axes when removing duplicate rows. All objectives see
    # identical samples, including those requiring distinct projected rows.
    first = np.sort(np.unique(x, axis=0, return_index=True)[1])
    if len(np.unique(y[first].astype(np.float32), axis=0)) != len(first):
        raise ValueError(f"Duplicate float32 PCA coordinates for {name}")
    return dict(x=x[first], labels=labels[first], rows=rows[first], y=y[first])


def fingerprint(data):
    h = hashlib.sha256()
    for key in ("x", "labels", "rows", "y"):
        a = np.ascontiguousarray(data[key])
        h.update(f"{key} {a.dtype.str} {a.shape}".encode())
        h.update(a.data)
    return h.hexdigest()


def freeze(raw, output, names, download=False):
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1, user_api="blas"):
        for name in names:
            data = arrays(name, raw, download)
            meta = dict(
                name=name,
                sha256=fingerprint(data),
                shape=data["x"].shape,
                classes=len(np.unique(data["labels"])),
            )
            path = output / f"{name}.npz"
            if path.exists():
                with np.load(path) as old:
                    if fingerprint(old) != meta["sha256"]:
                        raise ValueError(f"Refusing to overwrite changed input {name}")
            else:
                np.savez_compressed(path, **data)
            (output / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(meta, flush=True)
