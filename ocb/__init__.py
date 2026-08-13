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

# Columns never treated as model features. *All* co-temporal auroral / OCB
# boundary observations from the same orbital pass leak the target:
#
#   * ``b1_``..``b6_`` (with sub-variants b2e, b2i, b3a, b3b) — SSUSI nightside
#     auroral boundaries used by Longden et al.
#   * ``EQB_``         — equatorward auroral boundary (dayside / global IMAGE FUV).
#   * ``SUB_``         — subauroral boundary (dayside / global).
#
# All comparisons are case-insensitive so column names like ``EQB_mlat`` and
# ``eqb_mlat`` are both caught. Variant studies (AR-OCB, b2i-prior) opt the
# specific source columns back in via *lagged* copies — see
# ``ocb/models/variants.py``.
AUX_BOUNDARY_PREFIXES: Tuple[str, ...] = (
    "b1_",
    "b2_",
    "b2e_",
    "b2i_",
    "b3_",
    "b3a_",
    "b3b_",
    "b4_",
    "b5_",
    "b6_",
    "eqb_",
    "sub_",
)

NON_FEATURE_COLUMNS = {
    TIME_COLUMN,
    REGRESSION_TARGET,
    SPATIAL_COLUMN,
    "split",
    "QC",
    "qc",
    "Target",
    "year",
    "driver_datetime",
    "omni_datetime",
    "EPOCH_TIME_yyyy-mm-ddThh:mm:ss.sssZ",
    "is_northern_hemisphere",
    "requested_propagation_lag_minutes",
    "timing_residual_minutes",
}


@dataclass(frozen=True)
class PreparedFeatures:
    feature_columns: List[str]
    transformer: "Pipeline"  # noqa: F821
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray


def is_aux_boundary_column(name: str) -> bool:
    """True if ``name`` is a co-temporal auroral / OCB boundary observation.

    These leak the OCB target and so are excluded from the default feature set.
    Matching is case-insensitive so ``EQB_mlat`` and ``eqb_mlat`` are both
    caught. Variants (``ocb.models.variants``) re-introduce specific lagged
    copies on purpose for ablation studies.
    """

    lname = name.lower()
    return any(lname.startswith(prefix) for prefix in AUX_BOUNDARY_PREFIXES)


def get_numeric_feature_columns(
    df: pd.DataFrame,
    extra_exclude: Optional[Iterable[str]] = None,
    include_aux_boundaries: bool = False,
) -> List[str]:
    exclude = set(NON_FEATURE_COLUMNS)
    if extra_exclude:
        exclude.update(extra_exclude)
    columns: List[str] = []
    for c in df.columns:
        if c in exclude or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if not include_aux_boundaries and is_aux_boundary_column(c):
            continue
        columns.append(c)
    return columns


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
