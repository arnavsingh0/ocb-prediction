"""OCB Prediction — ML prediction of the magnetospheric open-closed boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__version__ = "1.0.0"

DATASET_NAMES: List[str] = [
    "dayside_north",
    "dayside_south",
    "nightside_north",
    "nightside_south",
    "global_north",
    "global_south",
]

REGRESSION_TARGET = "ocb_mlat"
SPATIAL_COLUMN = "ocb_mlt"
TIME_COLUMN = "datetime"

NON_FEATURE_COLUMNS = {
    TIME_COLUMN,
    REGRESSION_TARGET,
    SPATIAL_COLUMN,
    "split",
    "QC",
    "qc",
    "Target",
    "year",
}


@dataclass(frozen=True)
class PreparedFeatures:
    feature_columns: List[str]
    transformer: "Pipeline"  # noqa: F821
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray


def get_numeric_feature_columns(
    df: pd.DataFrame,
    extra_exclude: Optional[Iterable[str]] = None,
) -> List[str]:
    exclude = set(NON_FEATURE_COLUMNS)
    if extra_exclude:
        exclude.update(extra_exclude)
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def absolute_target(series: pd.Series) -> np.ndarray:
    return np.abs(series.to_numpy())


def build_classification_thresholds(train_target: np.ndarray) -> Dict[str, List[float] | float]:
    return {
        "median": float(np.median(train_target)),
        "quartiles": np.percentile(train_target, [0, 25, 50, 75, 100]).tolist(),
        "deciles": np.percentile(train_target, np.arange(0, 101, 10)).tolist(),
    }


def digitize_with_open_bounds(values: np.ndarray, bins: Sequence[float]) -> np.ndarray:
    open_bins = np.asarray(list(bins), dtype=float).copy()
    open_bins[0] = -np.inf
    open_bins[-1] = np.inf
    return np.digitize(values, open_bins) - 1


def build_classification_targets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = REGRESSION_TARGET,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, List[float] | float]]:
    train_abs = absolute_target(train_df[target_col])
    val_abs = absolute_target(val_df[target_col])
    test_abs = absolute_target(test_df[target_col])
    thresholds = build_classification_thresholds(train_abs)
    median = float(thresholds["median"])
    quartiles = thresholds["quartiles"]
    deciles = thresholds["deciles"]
    train_targets = {
        "binary": (train_abs >= median).astype(int),
        "4-bin": digitize_with_open_bounds(train_abs, quartiles),
        "10-bin": digitize_with_open_bounds(train_abs, deciles),
    }
    val_targets = {
        "binary": (val_abs >= median).astype(int),
        "4-bin": digitize_with_open_bounds(val_abs, quartiles),
        "10-bin": digitize_with_open_bounds(val_abs, deciles),
    }
    test_targets = {
        "binary": (test_abs >= median).astype(int),
        "4-bin": digitize_with_open_bounds(test_abs, quartiles),
        "10-bin": digitize_with_open_bounds(test_abs, deciles),
    }
    return train_targets, val_targets, test_targets, thresholds


def pick_activity_column(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    if "Kp" in df.columns:
        return "Kp", "kp"
    if "SYM/H_INDEX_nT" in df.columns:
        return "SYM/H_INDEX_nT", "symh"
    if "5-M_AE_nT" in df.columns:
        return "5-M_AE_nT", "ae"
    return None, None


def bucket_activity(df: pd.DataFrame) -> Tuple[pd.Series, str]:
    column, scheme = pick_activity_column(df)
    if column is None or scheme is None:
        labels = pd.Series(["unavailable"] * len(df), index=df.index, name="activity_level")
        return labels, "unavailable"
    values = df[column]
    if scheme == "kp":
        labels = pd.cut(values, bins=[-np.inf, 2, 4, np.inf], labels=["quiet", "moderate", "active"])
    elif scheme == "symh":
        labels = pd.cut(values, bins=[-np.inf, -50, -20, np.inf], labels=["active", "moderate", "quiet"])
    else:
        labels = pd.cut(values, bins=[-np.inf, 200, 500, np.inf], labels=["quiet", "moderate", "active"])
    labels = labels.astype("object").fillna("unavailable")
    return pd.Series(labels, index=df.index, name="activity_level"), column


def safe_predict_proba(model, x_values: np.ndarray) -> Optional[np.ndarray]:
    if not hasattr(model, "predict_proba"):
        return None
    return model.predict_proba(x_values)
