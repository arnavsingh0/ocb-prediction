"""Overfitting diagnostics: train vs val vs test error tables.

A model that memorises the training set will show a much lower train RMSE
than test RMSE. We also report the relative gap so it is easy to flag
sectors that need more regularisation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ocb.evaluation.metrics import regression_metrics


def _predict(model: Any, x: np.ndarray) -> Optional[np.ndarray]:
    if model is None or x is None or len(x) == 0:
        return None
    try:
        preds = model.predict(x)
    except Exception:
        return None
    arr = np.asarray(preds).reshape(-1)
    return arr


def overfit_table(
    model: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Train/val/test RMSE, MAE, R2 plus relative train-test gap."""
    out: Dict[str, float] = {}
    splits = (
        ("train", x_train, y_train),
        ("val", x_val, y_val),
        ("test", x_test, y_test),
    )
    for label, xs, ys in splits:
        preds = _predict(model, xs)
        if preds is None or len(ys) == 0:
            for m in ("rmse", "mae", "r2"):
                out[f"{label}_{m}"] = float("nan")
            continue
        m = regression_metrics(np.asarray(ys), preds)
        out[f"{label}_rmse"] = float(m["RMSE"])
        out[f"{label}_mae"] = float(m["MAE"])
        out[f"{label}_r2"] = float(m["R2"])
    train_rmse = out.get("train_rmse", float("nan"))
    test_rmse = out.get("test_rmse", float("nan"))
    if np.isfinite(train_rmse) and np.isfinite(test_rmse) and test_rmse > 0:
        out["gap_test_minus_train_rmse"] = float(test_rmse - train_rmse)
        out["gap_relative"] = float((test_rmse - train_rmse) / test_rmse)
        out["overfit_flag"] = bool((test_rmse - train_rmse) / test_rmse > 0.25)
    else:
        out["gap_test_minus_train_rmse"] = float("nan")
        out["gap_relative"] = float("nan")
        out["overfit_flag"] = False
    return out
