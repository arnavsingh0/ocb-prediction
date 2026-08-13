"""Residual analysis, activity breakdown, and bootstrap confidence intervals."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ocb import bucket_activity
from ocb.evaluation.metrics import classification_metrics, regression_metrics


def residual_frame(timestamps: pd.Series, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": pd.to_datetime(timestamps, format="mixed"),
        "actual": y_true,
        "predicted": y_pred,
        "residual": y_true - y_pred,
    })


def activity_breakdown(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: Optional[np.ndarray] = None,
    task: str = "classification",
) -> pd.DataFrame:
    activity_labels, activity_source = bucket_activity(test_df)
    records: List[Dict] = []
    for label in sorted(pd.Series(activity_labels).dropna().unique()):
        mask = activity_labels == label
        if mask.sum() == 0:
            continue
        if task == "regression":
            metrics = regression_metrics(y_true[mask], y_pred[mask])
        else:
            split_probs = None if probabilities is None else probabilities[mask]
            avg = "binary" if len(np.unique(y_true[mask])) <= 2 else "macro"
            metrics = classification_metrics(y_true[mask], y_pred[mask], split_probs, average=avg)
        metrics.update({"activity_level": str(label), "activity_source": activity_source, "count": int(mask.sum())})
        records.append(metrics)
    return pd.DataFrame(records)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(random_state)
    values = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        try:
            values.append(float(metric_fn(y_true[idx], y_pred[idx])))
        except ValueError:
            continue
    if not values:
        return {"mean": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "ci_lower": float(np.percentile(arr, 2.5)), "ci_upper": float(np.percentile(arr, 97.5))}


def block_bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[..., float],
    probabilities: Optional[np.ndarray] = None,
    n_bootstrap: int = 1000,
    block_size: int = 96,
    random_state: int = 42,
) -> Dict[str, float]:
    """Stationary block bootstrap appropriate for time-series residuals.

    The OCB pipeline samples at 15-minute cadence, so a ``block_size`` of 96
    covers one day — long enough to retain within-storm correlation while
    still giving many independent blocks across the 5-year test window.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        return {"mean": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    rng = np.random.default_rng(random_state)
    starts = np.arange(0, max(1, n - block_size + 1))
    blocks_needed = int(np.ceil(n / max(1, block_size)))
    values: List[float] = []
    for _ in range(n_bootstrap):
        picks = rng.choice(starts, size=blocks_needed, replace=True)
        idx_chunks = [np.arange(p, min(p + block_size, n)) for p in picks]
        idx = np.concatenate(idx_chunks)[:n]
        try:
            if probabilities is not None:
                values.append(float(metric_fn(y_true[idx], y_pred[idx], probabilities[idx])))
            else:
                values.append(float(metric_fn(y_true[idx], y_pred[idx])))
        except (ValueError, TypeError):
            continue
    if not values:
        return {"mean": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "ci_lower": float(np.percentile(arr, 2.5)),
        "ci_upper": float(np.percentile(arr, 97.5)),
    }
