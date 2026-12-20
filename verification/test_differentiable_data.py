"""Offline sampling and source-row checks for the optimization benchmarks."""

import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from benchmarks import differentiable_data as data


def test_coil20_fixed_sample():
    labels = np.repeat(np.arange(1, 21), 72)
    rows = data.sample(labels, n=1000)
    assert len(np.unique(rows)) == 1000
    np.testing.assert_array_equal(np.bincount(labels[rows])[1:], np.full(20, 50))
    # Pin row IDs across benchmarks, including changes to the sampling code.
    assert hashlib.sha256(rows.astype("<i4").tobytes()).hexdigest() == (
        "6c82717deb846782a8d4074c107317f06518e6e541f52e497184c3123d9bc111"
    )


def test_coil20_object_view_mapping(tmp_path, monkeypatch):
    path = tmp_path / "coil-20-proc.zip"
    with ZipFile(path, "w") as archive:
        for obj, view, pixel in [(20, 71, 255), (1, 71, 0), (2, 0, 128)]:
            buffer = BytesIO()
            Image.new("L", (128, 128), pixel).save(buffer, format="PNG")
            archive.writestr(f"coil-20-proc/obj{obj}__{view}.png", buffer.getvalue())
    selected = np.array([71, 72, 1439])
    monkeypatch.setattr(data, "sample", lambda labels, n: selected)
    x, labels, rows = data._coil20(path)
    assert x.shape == (3, 16384)
    np.testing.assert_array_equal(rows, selected)
    np.testing.assert_array_equal(labels, [1, 2, 20])
    np.testing.assert_allclose(x[:, 0], [0, 128 / 255, 1])
