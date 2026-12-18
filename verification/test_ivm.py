"""Silhouette bounds at fixed row count and number of observed classes."""

import json
from fractions import Fraction as F
from statistics import mean

import numpy as np
import pytest

from zadu import ZADU
from zadu.measures import internal_validation_measure

from .lean_ivm import EVIDENCE, bounds, exact_targets, row_scores, witness


def test_all_endpoints_through_thirty_rows():
    count = 0
    for n in range(3, 31):
        for k in range(2, n):
            count += 1
            for side, endpoint in bounds(n, k).items():
                points, labels = witness(n, k, side)
                assert len(points) == len(labels) == n
                assert len(set(labels)) == k
                assert mean(row_scores(points, labels)) == endpoint
                y = np.array(points, dtype=float)[:, None]
                label = np.array(labels)
                direct = internal_validation_measure.measure(y, label)
                runner = ZADU([{"id": "ivm"}], y).measure(y, label=label)[0]
                for result in (direct, runner):
                    assert abs(F(result["silhouette"]) - endpoint) < F(1, 10**12)
    assert count == 406


def test_binary_lower_rows():
    x, labels = witness(10, 2, "lower")
    assert list(row_scores(x, labels)) == [0, 0] + [-1] * 8


def test_zero_denominator_and_singletons():
    assert list(row_scores([0, 0, 0], [0, 1, 1])) == [0, 0, 0]
    assert bounds(10, 9) == {"lower": F(-1, 5), "upper": F(1, 5)}
    assert bounds(10, 3) == {"lower": F(-4, 5), "upper": 1}


@pytest.mark.parametrize("n,k", [(2, 1), (2, 2), (6, 6), (3, 4)])
def test_domain(n, k):
    with pytest.raises(ValueError):
        bounds(n, k)


@pytest.mark.parametrize("key", ["coordinates", "labels", "score", "scores"])
def test_changed_evidence(key):
    cases = json.loads(EVIDENCE.read_text())["cases"]
    c = next(c for c in cases if c["id"] == "ivm_lower_10_3")
    if key == "score":
        c[key] = "0"
    else:
        c[key].pop()
    with pytest.raises(ValueError, match="Exact Silhouette disagreement"):
        exact_targets(cases)
