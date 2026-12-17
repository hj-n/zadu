"""Regression checks for the T&C guide, exact targets and published scope."""

import json
from fractions import Fraction

import numpy as np
import pytest

from zadu import MEASURE, ZADU
from zadu.measures import trustworthiness_continuity
from zadu.registry import METRICS

from .tnc import CASES, ROOT, SPEC, compare, expected, reference, summary

RELEASED = [c for c in CASES if c["profile"] == "released"]
PATHS = SPEC["profiles"]["released"]["paths"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_reference_targets(case):
    values, rows = expected(case)
    assert values == tuple(map(Fraction, case["expected"]))
    assert all(0 <= score <= 1 for column in rows for score in column)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
@pytest.mark.parametrize("path", PATHS)
def test_global_and_local_scores(case, path):
    compare(case, path)


def test_tnc_spec_and_report():
    metric = next(item for item in METRICS if item.id == SPEC["metric_id"])
    assert metric.id == MEASURE.TNC.value
    assert metric.alias == "tnc" and metric.supports_local
    assert metric.load() is trustworthiness_continuity
    assert SPEC["schema_version"] == 1
    assert (ROOT.parent / SPEC["documentation"]).is_file()
    assert len({c["id"] for c in CASES}) == len(CASES)
    assert set(PATHS) == {"runner", "direct"}
    assert SPEC["comparison"]["absolute_tolerance"] == 1e-14
    assert SPEC["comparison"]["relative_tolerance"] == 0
    report = json.loads((ROOT / "results/tnc.json").read_text())
    assert report["metric_id"] == metric.id
    assert report["comparison"] == SPEC["comparison"]
    assert report["review"] == SPEC["review"]
    checks = report["comparisons"]
    by_id = {c["id"]: c for c in CASES}
    assert report["reference_only"] == []
    assert sorted((c["case"], c["path"]) for c in checks) == sorted(
        (name, path) for name in by_id for path in PATHS
    )
    for check in checks:
        assert (
            check["tie_method"]
            == SPEC["profiles"][by_id[check["case"]]["profile"]]["ties"]
        )
        assert check["expected"] == by_id[check["case"]]["expected"]
        assert 0 <= check["max_abs_error"] <= SPEC["comparison"]["absolute_tolerance"]
    assert report["max_abs_error"] == max(c["max_abs_error"] for c in checks)
    assert (ROOT / "results/tnc.md").read_text() == summary(report)


def test_shared_priority_matches_identity_and_respects_permutations():
    x = [[0], [1], [3], [7]]
    y = [[0], [2], [-2], [6]]
    assert reference(y, y, 1, "expected") == [(1, 1)] * 4
    order = [2, 0, 3, 1]
    result = reference(x, y, 1, "expected")
    assert reference([x[i] for i in order], [y[i] for i in order], 1, "expected") == [
        result[i] for i in order
    ]


@pytest.mark.parametrize("k", [0, 3, 4])
def test_neighborhood_domain(k):
    x = np.arange(4.0)[:, None]
    with pytest.raises(ValueError, match="k"):
        trustworthiness_continuity.measure(x, x, k=k)
    with pytest.raises(ValueError, match="k"):
        ZADU([{"id": "tnc", "params": {"k": k}}], x).measure(x)


def test_lean_evidence():
    from .lean_tnc import FORMAL, recorded_targets

    assert list(FORMAL["theorems"]) == [f"P{i}" for i in range(1, 7)]
    assert set(recorded_targets()) == {case["id"] for case in CASES}


def test_reject_incomplete_proof_or_extra_axiom():
    from .lean_tnc import audit

    with pytest.raises(ValueError, match="inventory"):
        audit("")
    for name in ("sorryAx", "unprovedAssumption"):
        with pytest.raises(ValueError, match="unexpected axioms"):
            audit(f"'TNC.normalization' depends on axioms: [propext, {name}]")


def test_wrong_local_target_is_detected():
    from .lean_tnc import EVIDENCE, exact_targets

    answers = json.loads(EVIDENCE.read_text(encoding="utf-8"))["cases"]
    answers[0]["rows"][0][0] = "1/2"
    with pytest.raises(ValueError, match="Exact reference disagreement"):
        exact_targets(answers)


def test_stale_lean_evidence(monkeypatch):
    from . import lean_tnc

    monkeypatch.setattr(lean_tnc, "source_hash", lambda: "changed")
    with pytest.raises(ValueError, match="Stale Lean evidence"):
        lean_tnc.recorded_targets()


def test_binary64_against_exact_rational(monkeypatch):
    # A binary64 rendering of 1/3 is distinct from the original fraction.
    case = next(c for c in RELEASED if c["id"] == "two_neighbors")
    monkeypatch.setitem(SPEC["comparison"], "absolute_tolerance", 0)
    with pytest.raises(AssertionError, match="two_neighbors / direct"):
        compare(case, "direct")
