"""Quantile-regression sanity checks."""

from __future__ import annotations

import numpy as np
import pytest

from ocb.models.quantile import quantile_pinball_loss, train_quantile_regressor


@pytest.mark.parametrize("backend_kwargs", [
    pytest.param({}, id="default"),
])
def test_quantile_predictions_are_ordered(backend_kwargs):
    rng = np.random.default_rng(42)
    n, d = 200, 4
    x = rng.normal(size=(n, d))
    y = x[:, 0] * 2.0 + rng.normal(scale=1.0, size=n)
    bundle = train_quantile_regressor(x, y, quantiles=[0.1, 0.5, 0.9], use_gpu=False)
    preds = bundle.predict(x)
    assert preds.shape == (n, 3)
    assert np.all(preds[:, 0] <= preds[:, 1] + 1e-9)
    assert np.all(preds[:, 1] <= preds[:, 2] + 1e-9)


def test_pinball_loss_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    # p10=0, p50=2, p90=4 for all rows.
    y_pred = np.tile(np.array([0.0, 2.0, 4.0]), (3, 1))
    metrics = quantile_pinball_loss(y_true, y_pred, [0.1, 0.5, 0.9])
    assert "pinball_q10" in metrics
    assert "pinball_q50" in metrics
    assert "pinball_q90" in metrics
    assert "coverage_p10_p90" in metrics
    # All true values are within [0, 4].
    assert metrics["coverage_p10_p90"] == 1.0
    assert metrics["interval_width_mean"] == 4.0
