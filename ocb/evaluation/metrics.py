"""Regression and classification metric calculations."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    climatology_prediction: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    metrics = {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }
    if climatology_prediction is not None:
        mse_model = mean_squared_error(y_true, y_pred)
        mse_clim = mean_squared_error(y_true, climatology_prediction)
        metrics["SkillScore"] = float(1.0 - (mse_model / mse_clim)) if mse_clim > 0 else float("nan")
    return metrics


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: Optional[np.ndarray] = None,
    average: str = "binary",
) -> Dict[str, float]:
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
    }
    unique_classes = np.unique(y_true)
    if probabilities is not None:
        try:
            if probabilities.ndim == 1 or (probabilities.ndim == 2 and probabilities.shape[1] == 1):
                bp = probabilities if probabilities.ndim == 1 else probabilities[:, 0]
                metrics["ROC_AUC"] = float(roc_auc_score(y_true, bp))
                metrics["PR_AUC"] = float(average_precision_score(y_true, bp))
                metrics["BrierScore"] = float(brier_score_loss(y_true, bp))
            elif probabilities.ndim == 2 and len(unique_classes) == 2:
                bp = probabilities[:, 1]
                metrics["ROC_AUC"] = float(roc_auc_score(y_true, bp))
                metrics["PR_AUC"] = float(average_precision_score(y_true, bp))
                metrics["BrierScore"] = float(brier_score_loss(y_true, bp))
            else:
                metrics["ROC_AUC"] = float(roc_auc_score(y_true, probabilities, multi_class="ovr"))
        except ValueError:
            metrics["ROC_AUC"] = float("nan")
            metrics["PR_AUC"] = float("nan")
            metrics["BrierScore"] = float("nan")
    metrics["ConfusionMatrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics
