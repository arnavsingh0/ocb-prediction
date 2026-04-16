"""Probability calibration and reliability diagrams."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def calibrate_classifier(estimator, x_train: np.ndarray, y_train: np.ndarray, cv, method: str = "sigmoid"):
    calibrator = CalibratedClassifierCV(estimator=estimator, method=method, cv=cv)
    calibrator.fit(x_train, y_train)
    return calibrator


def binary_calibration_frame(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    if probabilities.ndim == 2:
        probabilities = probabilities[:, 1]
    frac_pos, mean_pred = calibration_curve(y_true, probabilities, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted_probability": mean_pred, "fraction_of_positives": frac_pos})


def binary_curve_frames(y_true: np.ndarray, probabilities: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if probabilities.ndim == 2:
        probabilities = probabilities[:, 1]
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr}), pd.DataFrame({"precision": precision, "recall": recall})
