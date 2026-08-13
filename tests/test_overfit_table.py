"""Regression overfitting diagnostics."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

from ocb.evaluation.overfitting import overfit_table


def test_overfit_table_perfect_fit_has_zero_gap():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 3))
    y = (x @ np.array([1.0, -2.0, 0.5]))
    model = LinearRegression().fit(x, y)
    of = overfit_table(model, x[:60], y[:60], x[60:80], y[60:80], x[80:], y[80:])
    assert of["train_rmse"] < 1e-8
    assert of["test_rmse"] < 1e-8
    # Relative gap is 0/0 -> nan; flag must be False.
    assert of["overfit_flag"] is False


def test_overfit_table_flags_obvious_overfit():
    rng = np.random.default_rng(1)
    x_train = rng.normal(size=(20, 3))
    y_train = rng.normal(size=20)  # noise -> model memorises in 1NN regime
    x_test = rng.normal(size=(20, 3))
    y_test = rng.normal(size=20)

    class _MemoriseTrain:
        def __init__(self, x, y):
            self.x = x
            self.y = y

        def predict(self, x):
            return np.array([
                self.y[np.argmin(np.linalg.norm(self.x - row, axis=1))]
                for row in x
            ])

    model = _MemoriseTrain(x_train, y_train)
    of = overfit_table(model, x_train, y_train, x_test, y_test, x_test, y_test)
    assert of["train_rmse"] < 1e-8
    assert of["test_rmse"] > 0.1
    assert of["gap_test_minus_train_rmse"] > 0
    assert of["overfit_flag"] is True
