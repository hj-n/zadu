"""Fixed-label IVM regression cases for the standalone and planned APIs."""

from math import sqrt

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.engine.resolve import resolve_metric
from zadu.measures import internal_validation_measure as ivm

SIL = "silhouette"
CH = "calinski_harabasz"
DB = "davies_bouldin"
TINY = np.nextafter(0.0, 1.0)


@pytest.fixture(params=["direct", "runner"])
def score(request):
    def evaluate(points, labels, name=SIL, **kwargs):
        y = np.asarray(points, dtype=float).reshape(len(labels), -1)
        opts = dict(measure=name, **kwargs)
        if request.param == "direct":
            result = ivm.measure(y, labels, **opts)
        else:
            runner = ZADU([make_spec("ivm", **opts)], np.arange(len(y))[:, None])
            result = runner.measure(y, label=np.asarray(labels))[0]
        assert list(result) == [name.lower()]
        return result[name.lower()]

    return evaluate


@pytest.mark.parametrize("scale", [1.0, 2.0**900, 2.0**-900])
def test_silhouette_scale_and_offset(score, scale):
    y = (np.array([0.0, 8.0, 2.0]) + 1e10) * scale
    assert score(y, [-1, -1, 1]) == -1 / 3
    assert score([1, 1, 1], [0, 0, 1]) == 0


def test_silhouette_mixed_exponents(score):
    assert score(
        [0, TINY, 4 * TINY, np.finfo(float).max], [0, 0, 1, 2]
    ) == pytest.approx(17 / 48)


def test_large_integers_direct():
    y = np.array([0, 8, 2], dtype=np.int64)[:, None] + 2**60
    assert ivm.measure(y, [0, 0, 1]) == {SIL: -1 / 3}


def test_ch_scatter(score):
    y = np.array([0.0, 1.0, 1.0, 2.0]) + 2**52
    assert score(y, [0, 0, 1, 1], CH) == 2
    assert score([-1, 1, -2, 2], [0, 0, 1, 1], CH) == 0
    with pytest.raises(ValueError, match="all observations"):
        score([0.1] * 5, [0, 1, 0, 1, 0], CH)
    with pytest.raises(ValueError, match="within-class"):
        score([0.1, 0.1, 0.1, 3], [0, 0, 0, 1], CH)


def test_db_exact_centers(score):
    t = 2.0**-52
    assert score([-1, 1, -1 + t, 1 + t], [0, 0, 1, 1], DB) == 2**53
    assert score([0, 0, TINY], [0, 0, 1], DB) == 0
    with pytest.raises(ValueError, match="coincident"):
        score([0, 2, 1, 5], [0, 0, 1, 2], DB)
    with pytest.raises(ValueError, match="coincident"):
        score([0, 2, 4, 4], [0, 0, 1, 2], DB)


@pytest.mark.parametrize("q,expected", [(1, 2 / 9), (2, sqrt(6) / 9), (0.5, 4 / 27)])
def test_db_power_mean(score, q, expected):
    assert score(
        [0, 2, 4, 10, 11, 12], [0, 0, 0, 1, 1, 1], DB.upper(), q=q
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "p,q,expected",
    [
        (3.5, 1.5, ((1 + 3**1.5) / 2) ** (1 / 1.5) / (3**3.5 + 4**3.5) ** (1 / 3.5)),
        (1, TINY, sqrt(3) / 7),
        (1e300, 1e300, 3 / 4),
        (2, 1, 2 / 5),
    ],
)
def test_db_independent_exponents(score, p, q, expected):
    y = [[-3, 0], [-1, 0], [1, 0], [3, 0], [3, 4]]
    assert score(y, [-1] * 4 + [2], DB, p=p, q=q) == pytest.approx(
        expected, abs=1e-14, rel=0
    )


@pytest.mark.parametrize("name,y", [(CH, [0, TINY, 1]), (DB, [-1, 1, TINY])])
def test_overflow(score, name, y):
    with pytest.raises(OverflowError):
        score(y, [0, 0, 1], name)


@pytest.mark.parametrize("name", [SIL, CH, DB])
def test_class_count(score, name):
    for labels in ([0, 0, 0], [0, 1, 2]):
        with pytest.raises(ValueError):
            score([1, 2, 3], labels, name)


@pytest.mark.parametrize(
    "name,opts,exception",
    [
        (SIL, dict(p=2), ValueError),
        (CH, dict(q=1), ValueError),
        (DB, dict(p=0.9), ValueError),
        (DB, dict(q=0), ValueError),
        (DB, dict(p=np.inf), ValueError),
        (DB, dict(q=np.nan), ValueError),
        (DB, dict(q=True), TypeError),
        (DB, dict(p="2"), TypeError),
        (DB, dict(p=None), TypeError),
        (None, {}, TypeError),
    ],
)
def test_options(score, name, opts, exception):
    with pytest.raises(exception):
        score([0, 2, 3], [0, 0, 1], name, **opts)


def test_planning_and_combined_request():
    spec = make_spec("ivm", measure=DB.upper())
    request = resolve_metric(spec, 4)
    assert request.params == {"measure": DB, "p": 2, "q": 1}
    assert request.supplied == {"measure"}
    y = np.array([[0.0], [2.0], [10.0], [12.0]])
    runner = ZADU([make_spec("ivm"), spec, make_spec("ivm", measure=CH)], y)
    result = runner.measure(y, label=np.array(["a", "a", "b", "b"]))
    assert result == [{SIL: pytest.approx(1 - 1 / 9 - 1 / 11)}, {DB: 0.2}, {CH: 50}]
    assert not runner.last_run_info["resources"]
