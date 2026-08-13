"""Feature importance: permutation, SHAP, and MDI."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import shap
except Exception:
    shap = None


def compute_mdi_importance(model, feature_columns: List[str]) -> Dict[str, float]:
    """Mean Decrease in Impurity (Gini importance) from tree-based models."""
    importances = model.feature_importances_
    if len(importances) != len(feature_columns):
        logger.warning(
            "MDI importance length mismatch: %d importances vs %d feature columns; "
            "truncating to the shorter length.",
            len(importances), len(feature_columns),
        )
    n = min(len(importances), len(feature_columns))
    return {feature_columns[i]: float(importances[i]) for i in range(n)}


def compute_permutation_importance(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    feature_columns: List[str],
    n_repeats: int = 10,
    sample_size: int = 5000,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    from sklearn.inspection import permutation_importance

    rng = np.random.default_rng(random_state)
    n = min(sample_size, len(y_test))
    idx = np.sort(rng.choice(len(y_test), size=n, replace=False))
    perm = permutation_importance(model, x_test[idx], y_test[idx], n_repeats=n_repeats, random_state=random_state, n_jobs=-1)
    return {
        feat: {"mean": float(perm.importances_mean[i]), "std": float(perm.importances_std[i])}
        for i, feat in enumerate(feature_columns)
    }


def compute_shap_values(
    model,
    x_test: np.ndarray,
    feature_columns: List[str],
    sample_size: int = 5000,
    random_state: int = 42,
) -> Optional[Dict[str, float]]:
    if shap is None:
        logger.warning("SHAP not installed, skipping SHAP values.")
        return None
    rng = np.random.default_rng(random_state)
    n = min(sample_size, len(x_test))
    idx = np.sort(rng.choice(len(x_test), size=n, replace=False))
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(x_test[idx])
    if isinstance(sv, list):
        sv = sv[1]
    elif getattr(sv, "shape", None) is not None and len(sv.shape) == 3:
        sv = sv[:, :, 1]
    mean_abs = np.abs(sv).mean(axis=0)
    n = min(len(mean_abs), len(feature_columns))
    return {feature_columns[i]: float(mean_abs[i]) for i in range(n)}
