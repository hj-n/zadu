"""Public training contract across all supported measure aliases."""

import numpy as np
import pytest

from zadu import ZADU, make_spec
from zadu.registry import METRICS

torch = pytest.importorskip("torch")

# Keys are public output names. Keep them independent of implementation IDs.
SCORES = {
    "stress": "stress",
    "sn_stress": "scale_normalized_stress",
    "nm_stress": "non_metric_stress",
    "pr": "pearson_r",
    "srho": "soft_spearman_rho",
    "kl_div": "kl_divergence",
    "dtm": "distance_to_measure",
    "proc": "procrustes",
    "topo": "topographic_product",
    "tnc": "soft_trustworthiness soft_continuity",
    "ca_tnc": "soft_ca_trustworthiness soft_ca_continuity",
    "mrre": "soft_mrre_false soft_mrre_missing",
    "lcmc": "soft_lcmc",
    "nh": "soft_neighborhood_hit",
    "nd": "soft_neighbor_dissimilarity",
    "ivm": "silhouette",
    "dsc": "soft_distance_consistency",
    "cadi": "class_angular_distortion_index",
    "l_tnc": "soft_label_trustworthiness soft_label_continuity",
    "gi": "gap_index",
}
LABELED = {"ca_tnc", "l_tnc", "nh", "dsc", "ivm", "cadi"}
DIRECTIONAL = {"tnc", "ca_tnc", "mrre", "l_tnc"}
TEMPERATURE = DIRECTIONAL | {"srho", "nd", "lcmc", "nh", "dsc"}


def example(metric):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(47, 6))
    y = torch.tensor(rng.normal(size=(47, 2)), requires_grad=True)
    # CADI otherwise resamples on independent calls.
    params = {"random_seed": 42} if metric == "cadi" else {}
    return ZADU([make_spec(metric, **params)], x), y, np.arange(len(y)) % 4


def test_training_coverage():
    assert set(SCORES) | {"snc", "c_evm"} == {m.alias for m in METRICS}
    assert {m.alias for m in METRICS if m.alias in SCORES and m.needs_label} == LABELED


@pytest.mark.parametrize("metric", SCORES)
def test_loss_and_optimizer_contract(metric):
    runner, y, labels = example(metric)
    opts = {"label": labels} if metric in LABELED else {}
    explicit = opts.copy()
    if metric in DIRECTIONAL:
        explicit["objective"] = "mean"
    if metric == "gi":
        explicit["objective"] = "fixed"
    if metric in TEMPERATURE:
        explicit["temperature"] = 0.05

    initial = y.detach().clone()
    loss = runner.loss(y, **opts)
    assert loss.ndim == 0 and loss.dtype == y.dtype and loss.device == y.device
    loss.backward()
    assert y.grad.shape == y.shape and torch.isfinite(y.grad).all()
    result, h = runner.optimize(y, steps=2, lr=0.01, return_history=True, **explicit)
    assert isinstance(result, np.ndarray) and result.shape == tuple(y.shape)
    assert result.dtype == np.float64 and np.isfinite(result).all()
    torch.testing.assert_close(y, initial, rtol=0, atol=0)
    assert set(h) == {"loss", *SCORES[metric].split()}
    for series in h.values():
        assert (
            isinstance(series, list) and len(series) == 3 and np.isfinite(series).all()
        )
    assert h["loss"][0] == pytest.approx(loss.item(), rel=1e-10, abs=1e-12)
    step = np.argmin(h["gap_index"]) if metric == "gi" else -1
    final = runner.loss(torch.from_numpy(result), **opts)
    assert h["loss"][step] == pytest.approx(final.item(), rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("metric", SCORES)
def test_both_entry_points_reject_misused_options(metric):
    runner, y, labels = example(metric)
    opts = {"label": labels} if metric in LABELED else {}
    for method in (runner.loss, runner.optimize):
        with pytest.raises(ValueError, match="label"):
            method(y, label=None if metric in LABELED else labels)
        for bad in ("wrong", np.array(["soft"])):
            with pytest.raises(ValueError, match="objective"):
                method(y, objective=bad, **opts)
        with pytest.raises(ValueError, match="temperature"):
            method(y, temperature=0.0, **opts)


@pytest.mark.parametrize("metric", ["snc", "c_evm"])
def test_evaluation_only(metric):
    runner, y, _ = example(metric)
    for method in (runner.loss, runner.optimize):
        with pytest.raises(NotImplementedError):
            method(y)


def test_gi_requires_a_single_objective_name():
    runner, y, _ = example("gi")
    objective = np.array(["fixed", "soft"])
    with pytest.raises(ValueError, match="objective"):
        runner.loss(y, objective=objective)
    with pytest.raises(ValueError, match="objective"):
        runner.optimize(y, steps=1, objective=objective)
