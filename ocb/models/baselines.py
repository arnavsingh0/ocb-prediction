"""Baseline models: persistence, climatology, linear, and Newell-only."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression


class PersistenceRegressor:
    """Predict the next value as the previous observed target."""

    def __init__(self) -> None:
        self.last_train_value = 0.0

    def fit(self, y_train: np.ndarray) -> PersistenceRegressor:
        self.last_train_value = float(y_train[-1]) if len(y_train) else 0.0
        return self

    def predict(self, y_test: np.ndarray) -> np.ndarray:
        preds = np.empty(len(y_test), dtype=float)
        if len(preds) == 0:
            return preds
        preds[0] = self.last_train_value
        if len(preds) > 1:
            preds[1:] = y_test[:-1]
        return preds


class PersistenceClassifier:
    """Predict the next class as the previous observed class."""

    def __init__(self) -> None:
        self.last_train_label = 0

    def fit(self, y_train: np.ndarray) -> PersistenceClassifier:
        self.last_train_label = int(y_train[-1]) if len(y_train) else 0
        return self

    def predict(self, y_test: np.ndarray) -> np.ndarray:
        preds = np.empty(len(y_test), dtype=int)
        if len(preds) == 0:
            return preds
        preds[0] = self.last_train_label
        if len(preds) > 1:
            preds[1:] = y_test[:-1]
        return preds


class ClimatologyRegressor:
    """Predict the training-set mean OCB latitude."""

    def __init__(self) -> None:
        self.mean_value = 0.0

    def fit(self, y_train: np.ndarray) -> ClimatologyRegressor:
        self.mean_value = float(np.mean(y_train)) if len(y_train) else 0.0
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        return np.full(n_samples, self.mean_value, dtype=float)


class ClimatologyClassifier:
    """Predict the majority training class."""

    def __init__(self) -> None:
        self.majority_class = 0

    def fit(self, y_train: np.ndarray) -> ClimatologyClassifier:
        self.majority_class = int(np.bincount(y_train).argmax()) if len(y_train) else 0
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        return np.full(n_samples, self.majority_class, dtype=int)


class LinearRegressionBaseline:
    """Simple linear regression on the shared feature matrix."""

    def __init__(self) -> None:
        self.model = LinearRegression()

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> LinearRegressionBaseline:
        self.model.fit(x_train, y_train)
        return self

    def predict(self, x_values: np.ndarray) -> np.ndarray:
        return self.model.predict(x_values)


class LinearClassificationBaseline:
    """Logistic regression on the shared feature matrix."""

    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=10000)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> LinearClassificationBaseline:
        self.model.fit(x_train, y_train)
        return self

    def predict(self, x_values: np.ndarray) -> np.ndarray:
        return self.model.predict(x_values)

    def predict_proba(self, x_values: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x_values)


class NewellOnlyRegressor:
    """Regression baseline using only the Newell coupling function."""

    def __init__(self) -> None:
        self.model = LinearRegression()

    def fit(self, x_newell: np.ndarray, y_train: np.ndarray) -> NewellOnlyRegressor:
        self.model.fit(x_newell, y_train)
        return self

    def predict(self, x_newell: np.ndarray) -> np.ndarray:
        return self.model.predict(x_newell)


class NewellOnlyClassifier:
    """Classification baseline using only the Newell coupling function."""

    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=10000)

    def fit(self, x_newell: np.ndarray, y_train: np.ndarray) -> NewellOnlyClassifier:
        self.model.fit(x_newell, y_train)
        return self

    def predict(self, x_newell: np.ndarray) -> np.ndarray:
        return self.model.predict(x_newell)

    def predict_proba(self, x_newell: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x_newell)
