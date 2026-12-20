"""Fixed rows shared by the differentiable ZADU benchmarks."""

import gzip
import hashlib
import struct
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import load_iris, load_svmlight_file

DATASETS = ("fashion", "mnist", "usps", "iris", "coil20")

FILES = {
    "coil20": (
        "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/",
        "517c5594820eb40066ba0ff6842e7f09392bf7fde849bf9cb9c28445b0f29e88",
    ),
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
    path = directory / (
        filename if name in {"usps", "coil20"} else f"{name}-{filename}"
    )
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


def _coil20(path):
    """Use numeric object/view order, independent of the order in the ZIP."""
    from PIL import Image

    # Columbia COIL-20 processed collection, Nene, Nayar and Murase (1996).
    labels = np.repeat(np.arange(1, 21), 72)
    rows = sample(labels, n=1000)
    pixels = np.empty((len(rows), 128, 128), dtype=np.uint8)
    with ZipFile(path) as archive:
        for index, row in enumerate(rows):
            member = f"coil-20-proc/obj{labels[row]}__{row % 72}.png"
            with archive.open(member) as stream, Image.open(stream) as image:
                if image.size != (128, 128) or image.mode != "L":
                    raise ValueError(f"Unexpected image format for {member}")
                pixels[index] = np.asarray(image)
    return pixels.reshape(len(rows), -1) / 255.0, labels[rows], rows


def dataset(name, directory, download):
    """Return original features, labels and zero-based source row indices."""
    if name == "coil20":
        path = source(directory, name, "coil-20-proc.zip", FILES[name][1], download)
        return _coil20(path)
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
