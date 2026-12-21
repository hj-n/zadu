"""Cross-check public optimization against an explicit Adam training loop."""

import numpy as np
import pytest

from benchmarks import benchmark_training as bench
from benchmarks import validate_training as validation
from zadu import ZADU, make_spec

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("case", bench.CASES)
def test_adam_trajectory_and_returned_layout(case):
    rng = np.random.default_rng(42)
    n = 48
    data = dict(
        x=rng.normal(size=(n, 6)), y=rng.normal(size=(n, 2)), labels=np.arange(n) % 4
    )
    steps, lr = 4, 0.03
    info, arrays = validation.evaluate(data, "fixture", case, steps, lr)
    metric, params, options = bench.settings(case)
    if metric in bench.LABELS:
        options["label"] = data["labels"]
    runner = ZADU([make_spec(metric, **params)], data["x"])
    y = torch.tensor(data["y"], requires_grad=True)
    optimizer = torch.optim.Adam([y], lr=lr, foreach=False)
    losses = []
    trials = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = runner.loss(y, **options)
        losses.append(loss.item())
        trials.append(y.detach().numpy().copy())
        if step != steps:
            loss.backward()
            if step == 0:
                np.testing.assert_allclose(
                    y.grad, arrays["gradient"], rtol=1e-10, atol=1e-12
                )
            optimizer.step()
    np.testing.assert_allclose(info["history"]["loss"], losses, rtol=1e-9, atol=1e-11)
    if metric == "gi":
        scores = [runner.measure(t)[0]["gap_index"] for t in trials]
        np.testing.assert_allclose(
            info["history"]["gap_index"], scores, rtol=1e-10, atol=1e-12
        )
        expected = int(np.argmin(scores))
    else:
        expected = steps
    assert info["selected"] == expected
    np.testing.assert_allclose(arrays["final"], trials[expected], rtol=1e-9, atol=1e-11)


def test_soft_score_may_improve_while_hard_score_worsens():
    # A regression in history accounting must fail, even though agreement
    # in the direction of change is not a property of the relaxation.
    info = dict(
        history={
            "loss": [0.25, 0.16, 0.09],
            "soft_neighbor_dissimilarity": [0.5, 0.4, 0.3],
        },
        scores=[{"neighbor_dissimilarity": 2.0}, {"neighbor_dissimilarity": 3.0}],
        loss=[0.25, 0.09],
        selected=2,
        options={},
    )
    validation.check_history(info, 50, 3, 2)
    info["history"]["soft_neighbor_dissimilarity"][1] = 0.16
    with pytest.raises(AssertionError):
        validation.check_history(info, 50, 3, 2)
