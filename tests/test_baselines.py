"""Tests for baseline model implementations."""

import numpy as np
import pytest

from ocb.models.baselines import (
    ClimatologyClassifier,
    ClimatologyRegressor,
    PersistenceClassifier,
    PersistenceRegressor,
)


class TestPersistenceRegressor:
    def test_first_prediction_uses_last_train(self):
        y_train = np.array([1.0, 2.0, 3.0])
        y_test = np.array([4.0, 5.0, 6.0])
        model = PersistenceRegressor()
        model.fit(y_train)
        preds = model.predict(y_test)
        assert preds[0] == pytest.approx(3.0), "First prediction should be last training value"

    def test_subsequent_predictions_are_shifted(self):
        y_train = np.array([10.0])
        y_test = np.array([1.0, 2.0, 3.0, 4.0])
        model = PersistenceRegressor()
        model.fit(y_train)
        preds = model.predict(y_test)
        np.testing.assert_array_equal(preds[1:], y_test[:-1])

    def test_empty_test(self):
        model = PersistenceRegressor()
        model.fit(np.array([1.0]))
        preds = model.predict(np.array([]))
        assert len(preds) == 0


class TestPersistenceClassifier:
    def test_first_prediction_uses_last_train(self):
        y_train = np.array([0, 1, 1])
        y_test = np.array([0, 1, 0])
        model = PersistenceClassifier()
        model.fit(y_train)
        preds = model.predict(y_test)
        assert preds[0] == 1


class TestClimatologyRegressor:
    def test_predicts_mean(self):
        y_train = np.array([2.0, 4.0, 6.0])
        model = ClimatologyRegressor()
        model.fit(y_train)
        preds = model.predict(5)
        assert all(p == pytest.approx(4.0) for p in preds)


class TestClimatologyClassifier:
    def test_predicts_majority(self):
        y_train = np.array([0, 0, 0, 1, 1])
        model = ClimatologyClassifier()
        model.fit(y_train)
        preds = model.predict(3)
        assert all(p == 0 for p in preds)

    def test_predicts_majority_class_1(self):
        y_train = np.array([0, 1, 1, 1])
        model = ClimatologyClassifier()
        model.fit(y_train)
        preds = model.predict(2)
        assert all(p == 1 for p in preds)
