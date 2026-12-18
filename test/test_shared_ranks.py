"""One exact rank stream can supply two distinct tie semantics."""

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.backends.numpy_backend import NumpyResourceProvider


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("identical", [False, True])
def test_shared_ranks_match_standalone(monkeypatch, reverse, identical):
    rng = np.random.default_rng(42)
    x = rng.integers(-2, 3, (49, 3)).astype(float)
    y = x.copy() if identical else rng.integers(-2, 3, (49, 2)).astype(float)
    labels = np.arange(len(x)) % 4
    specs = [
        make_spec("tnc", k=4),
        make_spec("ca_tnc", k=6),
        make_spec("mrre", k=8),
        make_spec("tnc", k=3, tie_method="index"),
    ]
    if reverse:
        specs.reverse()
    expected = [ZADU([s], x, return_local=True).measure(y, labels) for s in specs]

    def redundant(*args, **kwargs):
        pytest.fail("unexpected second ranking pass")

    monkeypatch.setattr(NumpyResourceProvider, "build_rank_comparisons", redundant)
    runner = ZADU(specs, x, return_local=True)
    scores, local = runner.measure(y, labels)
    for i, (gold, points) in enumerate(expected):
        assert scores[i] == gold[0]
        np.testing.assert_equal(local[i], points[0])
    records = {r["kind"]: r for r in runner.last_run_info["resources"]}
    assert records["rank_comparisons"]["details"]["shared_with"] == "expected_tnc"
    for kind in ("rank_comparisons", "expected_tnc"):
        assert records[kind]["released"]
