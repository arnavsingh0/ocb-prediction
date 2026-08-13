"""Probability calibration and reliability diagrams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_curve,
)


def calibrate_classifier(estimator, x_train: np.ndarray, y_train: np.ndarray, cv, method: str = "sigmoid"):
    calibrator = CalibratedClassifierCV(estimator=estimator, method=method, cv=cv)
    calibrator.fit(x_train, y_train)
    return calibrator


@dataclass
class CalibrationSelection:
    method: str
    brier_val: float
    sigmoid_brier: float
    isotonic_brier: float
    model: object


def select_best_calibration(
    estimator,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cv,
) -> CalibrationSelection:
    """Fit sigmoid and isotonic calibrators, pick the lower-Brier winner on val.

    This beats the old hard-coded ``method="sigmoid"`` choice because
    isotonic calibration is strictly better for tree ensembles with enough
    validation data while sigmoid still wins for small-N linear models.
    """
    sigmoid = CalibratedClassifierCV(estimator=clone(estimator), method="sigmoid", cv=cv)
    sigmoid.fit(x_train, y_train)
    s_probs = sigmoid.predict_proba(x_val)[:, 1]
    s_brier = float(brier_score_loss(y_val, s_probs))

    try:
        isotonic = CalibratedClassifierCV(estimator=clone(estimator), method="isotonic", cv=cv)
        isotonic.fit(x_train, y_train)
        i_probs = isotonic.predict_proba(x_val)[:, 1]
        i_brier = float(brier_score_loss(y_val, i_probs))
    except Exception:
        isotonic = None
        i_brier = float("inf")

    if isotonic is not None and i_brier < s_brier:
        return CalibrationSelection(
            method="isotonic", brier_val=i_brier, sigmoid_brier=s_brier,
            isotonic_brier=i_brier, model=isotonic,
        )
    return CalibrationSelection(
        method="sigmoid", brier_val=s_brier, sigmoid_brier=s_brier,
        isotonic_brier=i_brier, model=sigmoid,
    )


def tune_decision_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    grid_size: int = 201,
) -> Dict[str, float]:
    """Sweep thresholds on validation probabilities.

    Returns the best threshold under Youden-J and F1 plus their achieved
    scores. Use the train-median threshold (0.5 on calibrated probabilities)
    as a reference in the caller.
    """
    val_probs = np.asarray(val_probs)
    if val_probs.ndim == 2:
        val_probs = val_probs[:, 1]
    thresholds = np.linspace(0.0, 1.0, grid_size)
    best_f1 = {"threshold": 0.5, "score": -1.0}
    best_j = {"threshold": 0.5, "score": -1.0}
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_val == 1)))
        fn = int(np.sum((preds == 0) & (y_val == 1)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        tn = int(np.sum((preds == 0) & (y_val == 0)))
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        j = tpr - fpr
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1["score"]:
            best_f1 = {"threshold": float(t), "score": float(f1)}
        if j > best_j["score"]:
            best_j = {"threshold": float(t), "score": float(j)}
    return {
        "f1_threshold": best_f1["threshold"],
        "f1_score": best_f1["score"],
        "youden_threshold": best_j["threshold"],
        "youden_score": best_j["score"],
    }


def binary_calibration_frame(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    if probabilities.ndim == 2:
        probabilities = probabilities[:, 1]
    frac_pos, mean_pred = calibration_curve(y_true, probabilities, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted_probability": mean_pred, "fraction_of_positives": frac_pos})


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly subsample a monotonic ROC/PR curve to ``max_points`` rows.

    Always preserves the first and last points so curve endpoints remain exact.
    """
    n = len(x)
    if n <= max_points:
        return x, y
    idx = np.linspace(0, n - 1, max_points).round().astype(int)
    idx = np.unique(np.concatenate([[0], idx, [n - 1]]))
    return x[idx], y[idx]


def binary_curve_frames(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    max_points: int = 1000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if probabilities.ndim == 2:
        probabilities = probabilities[:, 1]
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    fpr, tpr = _downsample_curve(fpr, tpr, max_points=max_points)
    precision, recall = _downsample_curve(precision, recall, max_points=max_points)
    return (
        pd.DataFrame({"fpr": fpr, "tpr": tpr}),
        pd.DataFrame({"precision": precision, "recall": recall}),
    )
