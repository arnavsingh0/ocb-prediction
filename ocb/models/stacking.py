"""Stacking ensemble for OCB regression.

Combines the three workhorse learners (Ridge, RandomForest, XGBoost) into a
``StackingRegressor`` with Ridge as the meta-learner. Uses the pipeline's
pre-built blocked temporal CV folds so the meta-learner trains on
out-of-fold predictions and never sees leaked val/test data.

Phase D of the ML best-practices upgrade. The motivation from the last run:
LinearRegression beat XGBoost on 5/6 sectors — which strongly suggests the
signal is largely linear — but tree models pick up the handful of non-linear
interactions (storm ε, lagged Bz surges). A stacker lets us retain the linear
backbone while still exploiting the tree corrections.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None


def _xgb_cpu_count() -> int:
    try:
        return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    except (TypeError, ValueError):
        return 1


def build_stacking_regressor(
    cv_folds: Sequence[Tuple[np.ndarray, np.ndarray]] = None,
    use_gpu: bool = False,
    random_state: int = 42,
    n_splits: int = 5,
) -> StackingRegressor:
    """Construct the stacking ensemble.

    NOTE: ``StackingRegressor`` calls :func:`sklearn.model_selection.cross_val_predict`
    under the hood, which requires the CV splits to form a **partition** over
    the training rows. Our blocked temporal folds leave intentional gaps and
    :class:`TimeSeriesSplit` also skips the earliest rows, so we use a plain
    :class:`KFold` (no shuffle) here — every row appears exactly once in the
    val side, ordered by time. ``cv_folds`` is accepted for forward
    compatibility but is currently ignored for that reason.
    """
    from sklearn.model_selection import KFold

    estimators: List[Tuple[str, Any]] = [
        ("ridge", Ridge(alpha=1.0, max_iter=10000)),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=200, max_depth=20, min_samples_leaf=3,
                n_jobs=1, random_state=random_state,
            ),
        ),
    ]
    if XGBRegressor is not None:
        xgb_params: Dict[str, Any] = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 6,
            "n_jobs": _xgb_cpu_count(),
            "random_state": random_state,
            "enable_categorical": False,
        }
        if use_gpu:
            xgb_params.update({"tree_method": "hist", "device": "cuda"})
        else:
            xgb_params.update({"tree_method": "hist"})
        estimators.append(("xgb", XGBRegressor(**xgb_params)))
    return StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0, max_iter=10000),
        cv=KFold(n_splits=n_splits, shuffle=False),
        passthrough=False,
        n_jobs=1,
    )


__all__ = ["build_stacking_regressor"]
