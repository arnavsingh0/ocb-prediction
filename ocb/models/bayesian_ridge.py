"""Sign-constrained Bayesian Ridge regression.

``BayesianRidge`` is a Tikhonov-regularised linear regressor with a
Gaussian prior on the coefficients whose precision is learned from the
data (see :class:`sklearn.linear_model.BayesianRidge`). The stock model
imposes a *zero-mean* prior: coefficients are free to take either sign.

In the OCB context, physics tells us the *sign* of several coefficients
with very high confidence (e.g. stronger Newell coupling drives the OCB
equatorward in the northern hemisphere). Leaving the signs unconstrained
occasionally produces coefficients of the wrong sign on a single lag when
two lags are nearly collinear, which is a classic multicollinearity
pathology, not a physical result.

``BayesRidgeSigned`` fits the stock ``BayesianRidge`` and then *projects*
the coefficient vector onto the sign-constrained cone::

    beta_j* = sign_j * max(sign_j * beta_j, 0)   if sign_j != 0
    beta_j* = beta_j                              if sign_j == 0

This is the Bayesian-prior-through-post-hoc-projection recipe recommended
by Willard et al. (2022) for the "broad-sense" PIML family. The intercept
is re-fit on the training residuals after projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import BayesianRidge


@dataclass
class BayesRidgeSigned(BaseEstimator, RegressorMixin):
    """Bayesian Ridge with hemisphere-appropriate sign constraints.

    Parameters
    ----------
    feature_columns : sequence of str
        The names of the columns fed into ``fit``, in order. Used to
        translate ``sign_map`` into a coefficient-index mask.
    sign_map : dict[str, int]
        Feature-name-keyed sign constraints. Values in {-1, 0, +1}.
        Lagged / running-mean variants inherit the sign of the parent
        feature by prefix match.
    alpha_1, alpha_2, lambda_1, lambda_2, n_iter, tol : passthrough
        Forwarded to :class:`sklearn.linear_model.BayesianRidge`.
    """

    feature_columns: Sequence[str] = field(default_factory=tuple)
    sign_map: Dict[str, int] = field(default_factory=dict)
    alpha_1: float = 1e-6
    alpha_2: float = 1e-6
    lambda_1: float = 1e-6
    lambda_2: float = 1e-6
    n_iter: int = 300
    tol: float = 1e-3

    def _build_signs(self) -> np.ndarray:
        signs = np.zeros(len(self.feature_columns), dtype=int)
        for i, name in enumerate(self.feature_columns):
            if name in self.sign_map:
                signs[i] = int(self.sign_map[name])
                continue
            for key, s in self.sign_map.items():
                if name.startswith(key):
                    signs[i] = int(s)
                    break
        return signs

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        self.model_ = BayesianRidge(
            alpha_1=self.alpha_1,
            alpha_2=self.alpha_2,
            lambda_1=self.lambda_1,
            lambda_2=self.lambda_2,
            max_iter=self.n_iter,
            tol=self.tol,
        )
        self.model_.fit(X, y)
        coef = np.asarray(self.model_.coef_, dtype=float)
        signs = self._build_signs()
        # Project onto the sign cone.
        for i, s in enumerate(signs):
            if s == 0:
                continue
            if np.sign(coef[i]) != s:
                coef[i] = 0.0
        self.coef_ = coef
        # Re-fit the intercept on the training residuals so predictions
        # stay unbiased after projection.
        fitted_mean = X @ coef
        self.intercept_ = float(np.mean(y - fitted_mean))
        self.signs_ = signs
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return X @ self.coef_ + self.intercept_

    def get_params(self, deep: bool = True):
        return {
            "feature_columns": self.feature_columns,
            "sign_map": self.sign_map,
            "alpha_1": self.alpha_1,
            "alpha_2": self.alpha_2,
            "lambda_1": self.lambda_1,
            "lambda_2": self.lambda_2,
            "n_iter": self.n_iter,
            "tol": self.tol,
        }

    def set_params(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        return self
