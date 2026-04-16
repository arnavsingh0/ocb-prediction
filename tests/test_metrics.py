"""Tests for metric calculation functions."""

import numpy as np
import pytest

from ocb.evaluation.metrics import classification_metrics, regression_metrics


class TestRegressionMetrics:
    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = regression_metrics(y, y)
        assert m["RMSE"] == pytest.approx(0.0)
        assert m["MAE"] == pytest.approx(0.0)
        assert m["R2"] == pytest.approx(1.0)

    def test_skill_score_better_than_climatology(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 3.9, 5.1])
        clim = np.full_like(y_true, y_true.mean())
        m = regression_metrics(y_true, y_pred, climatology_prediction=clim)
        assert m["SkillScore"] > 0, "Good model should have positive skill score"

    def test_skill_score_worse_than_climatology(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([5.0, 1.0, 5.0, 1.0, 5.0])
        clim = np.full_like(y_true, y_true.mean())
        m = regression_metrics(y_true, y_pred, climatology_prediction=clim)
        assert m["SkillScore"] < 0, "Bad model should have negative skill score"


class TestClassificationMetrics:
    def test_perfect_classification(self):
        y = np.array([0, 1, 0, 1, 1])
        m = classification_metrics(y, y)
        assert m["Accuracy"] == pytest.approx(1.0)
        assert m["F1"] == pytest.approx(1.0)

    def test_with_probabilities(self):
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 1])
        probs = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.3, 0.7]])
        m = classification_metrics(y_true, y_pred, probabilities=probs)
        assert "ROC_AUC" in m
        assert "BrierScore" in m
        assert 0 <= m["ROC_AUC"] <= 1

    def test_confusion_matrix_shape(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 2, 2, 0])
        m = classification_metrics(y_true, y_pred, average="macro")
        cm = np.array(m["ConfusionMatrix"])
        assert cm.shape == (3, 3)
