"""Residual learning on top of a physics-only baseline.

The :class:`ResidualRegressor` wraps a standard scikit-learn-compatible
learner and teaches it to predict the residuals of a *frozen* physics
baseline (typically a linear fit on ``Newell_Coupling``). The final
prediction is

.. math::
    \\hat y = f_{\\text{phys}}(x_{\\text{Newell}}) + f_{\\text{ML}}(x).

This is the hybrid / residual-modeling branch of physics-informed ML in
the Willard et al. (2022) taxonomy: the ML learner is **biased toward
the physics baseline** by construction and typically needs less data to
reach the same skill.

Usage
-----
>>> from sklearn.linear_model import Ridge
>>> phys = LinearRegression().fit(X_train[:, [newell_idx]], y_train)
>>> res = ResidualRegressor(base_estimator=Ridge(), phys_model=phys,
...                         phys_feature_indices=[newell_idx])
>>> res.fit(X_train, y_train)
>>> y_pred = res.predict(X_test)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone


@dataclass
class ResidualRegressor(BaseEstimator, RegressorMixin):
    """Residual learner on top of a frozen physics baseline.

    Parameters
    ----------
    base_estimator : scikit-learn regressor
        The model that will learn the residual :math:`y - f_{\\text{phys}}(x)`.
    phys_model : fitted regressor
        A *fitted* physics baseline exposing ``predict``. Must have been
        trained on ``X[:, phys_feature_indices]``. Frozen at fit time.
    phys_feature_indices : sequence of int
        Column indices into the full feature matrix that ``phys_model``
        consumes (typically the index of ``Newell_Coupling``).
    """

    base_estimator: BaseEstimator
    phys_model: BaseEstimator
    phys_feature_indices: Sequence[int]

    def _phys_predict(self, X: np.ndarray) -> np.ndarray:
        cols = np.asarray(self.phys_feature_indices, dtype=int)
        sub = X[:, cols]
        return np.asarray(self.phys_model.predict(sub)).reshape(-1)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        phys_pred = self._phys_predict(X)
        residual = y - phys_pred
        self.base_estimator_ = clone(self.base_estimator)
        self.base_estimator_.fit(X, residual)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        phys_pred = self._phys_predict(X)
        residual_pred = np.asarray(self.base_estimator_.predict(X)).reshape(-1)
        return phys_pred + residual_pred

    def get_params(self, deep: bool = True):  # noqa: D401
        return {
            "base_estimator": self.base_estimator,
            "phys_model": self.phys_model,
            "phys_feature_indices": self.phys_feature_indices,
        }

    def set_params(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        return self
