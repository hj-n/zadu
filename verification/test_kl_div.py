"""Numerical checks accompanying the three KL theorems."""

import json
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import exp, fsum, log

import pytest

from .checks import DATA
from .lean_kl_div import (
    EVIDENCE,
    SCALES,
    density_intervals,
    exact_targets,
    log_bounds,
    recorded_targets,
    scale_intervals,
    squared,
)
from .reference.pairs import conditional, distributions


@pytest.mark.parametrize("x", [F(1, 100), F(5, 7), F(1), F(17, 16), F(2), F(109)])
def test_log_enclosures(x):
    lo, hi = log_bounds(x)
    with localcontext() as ctx:
        ctx.prec = 85
        observed = F((Decimal(x.numerator) / x.denominator).ln())
    assert lo <= observed <= hi
    assert hi - lo < F(1, 10**35)


def test_density_rank_reversal():
    def bounds(name):
        data = DATA[name]
        return density_intervals(
            squared(data["original"]), squared(data["projection"]), F(1, 10)
        )

    (ka, da), (kb, db) = map(bounds, ["kl_a", "kl_b"])
    assert da[1] < db[0]
    assert kb[1] < ka[0]
    for kl, d in [(ka, da), (kb, db)]:
        L = 1 + 4 * exp(-10)
        assert d[1] ** 2 / 2 < kl[0]
        assert kl[1] < d[0] * log(5 / L)
    assert recorded_targets()["dtm_tetrahedron_density"][0] == 0


@pytest.mark.parametrize("k", [2, 2.5, 3])
def test_perplexity_endpoints(k):
    square = DATA["kl_square"]["original"]
    p = conditional(square, k)
    for i in range(4):
        row = [v for (a, _), v in p.items() if a == i]
        assert fsum(row) == pytest.approx(1)
        assert exp(-fsum(v * log(v) for v in row if v)) == pytest.approx(k)
        if k == 2:
            assert sorted(row) == [0, 0.5, 0.5]
        if k == 3:
            assert row == [1 / 3] * 3


def test_common_target():
    # The middle row alone has two equidistant neighbors.
    with pytest.raises(ValueError, match="Row 1"):
        conditional([[0], [1], [2]], 1.5)
    constant = [[1], [1], [1], [1]]
    assert set(conditional(constant, 3).values()) == {1 / 3}
    for k in (0, 2.99, 4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Row 0"):
            conditional(constant, k)


def test_scale_witness():
    data = DATA["kl_scale"]
    x, y = data["original"], data["projection"]
    k = exp(log(104) - 100 / 104 * log(100))
    for (i, j), v in conditional(x, k).items():
        assert v == pytest.approx(
            (100 if i // 2 == j // 2 else 1) / 104, abs=1e-14, rel=0
        )
    intervals = []
    for t, (q, interval) in zip(SCALES, scale_intervals(squared(y)), strict=True):
        assert sum(q) == 1
        z = [[float(t * v)] for v, in y]
        result, _ = distributions("kl_div", x, z, method="tsne", perplexity=k)
        assert max(abs(F(result["kl_divergence"]) - u) for u in interval) < F(1, 10**12)
        intervals.append(interval)
    a, b, c, d, e = intervals
    assert b[1] < min(a[0], c[0])
    assert d[1] < min(c[0], e[0])


def test_altered_scale_evidence():
    answers = json.loads(EVIDENCE.read_text())["cases"]
    case = next(c for c in answers if c["id"] == "kl_scale_tsne")
    case["scale"]["q"][0][0][1] = "1"
    with pytest.raises(ValueError, match="Student probabilities"):
        exact_targets(answers)
