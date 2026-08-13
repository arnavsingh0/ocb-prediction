"""Quantile regression model variants.

Predicts the 10th, 50th, and 90th percentile of the OCB MLat conditional
on solar-wind inputs. Used by the continuous polar plot to draw a
probability-density ring around the deterministic boundary.

Implementation:

* Preferred: XGBoost 2.0+ with ``objective="reg:quantileerror"`` and a vector
  ``quantile_alpha=[0.1, 0.5, 0.9]`` (single multi-output booster).
* Fallback: three independent ``GradientBoostingRegressor(loss="quantile",
  alpha=q)`` fits.

Both implementations expose a thin ``QuantileBundle`` wrapper so the rest of
the pipeline can call ``predict(x)`` and get a ``(n, 3)`` matrix in
[p10, p50, p90] order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ocb.models.registry import (
    _hemisphere_sign_map,
    build_monotone_constraint_tuple,
)

try:
    import xgboost as xgb
except Exception:
    xgb = None

try:
    from sklearn.ensemble import GradientBoostingRegressor
except Exception:
    GradientBoostingRegressor = None

logger = logging.getLogger(__name__)


DEFAULT_QUANTILES: List[float] = [0.1, 0.5, 0.9]


@dataclass
class QuantileBundle:
    """A trained quantile model that predicts ``[p10, p50, p90]`` per row."""

    backend: str
    quantiles: List[float]
    estimators: Any  # Either one xgboost model or list of three sklearn ones.

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.backend == "xgboost":
            preds = self.estimators.predict(x)
            preds = np.asarray(preds)
            if preds.ndim == 1:
                preds = preds.reshape(-1, 1)
            # Sort each row so p10 <= p50 <= p90 even if XGB's leaves cross.
            return np.sort(preds, axis=1)
        elif self.backend == "sklearn":
            cols = [est.predict(x).reshape(-1, 1) for est in self.estimators]
            stacked = np.hstack(cols)
            return np.sort(stacked, axis=1)
        else:
            raise ValueError(f"Unknown quantile backend {self.backend}")


def _fit_xgb_quantile(
    x_train: np.ndarray,
    y_train: np.ndarray,
    quantiles: List[float],
    use_gpu: bool = False,
    n_estimators: int = 200,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    n_jobs: int = 1,
    random_state: int = 42,
    monotone_constraints: Optional[str] = None,
) -> QuantileBundle:
    if xgb is None:
        raise RuntimeError("xgboost is not available")
    params: Dict[str, Any] = {
        "objective": "reg:quantileerror",
        "quantile_alpha": list(quantiles),
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "tree_method": "hist",
        "n_jobs": int(n_jobs),
        "random_state": int(random_state),
    }
    if use_gpu:
        params["device"] = "cuda"
    if monotone_constraints:
        params["monotone_constraints"] = monotone_constraints
    model = xgb.XGBRegressor(**params)
    model.fit(x_train, y_train)
    return QuantileBundle(backend="xgboost", quantiles=list(quantiles), estimators=model)


def _fit_sklearn_quantile(
    x_train: np.ndarray,
    y_train: np.ndarray,
    quantiles: List[float],
    n_estimators: int = 200,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    random_state: int = 42,
) -> QuantileBundle:
    if GradientBoostingRegressor is None:
        raise RuntimeError("sklearn GradientBoostingRegressor is not available")
    estimators = []
    for q in quantiles:
        est = GradientBoostingRegressor(
            loss="quantile",
            alpha=float(q),
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            random_state=int(random_state),
        )
        est.fit(x_train, y_train)
        estimators.append(est)
    return QuantileBundle(backend="sklearn", quantiles=list(quantiles), estimators=estimators)


def train_quantile_regressor(
    x_train: np.ndarray,
    y_train: np.ndarray,
    quantiles: Optional[List[float]] = None,
    use_gpu: bool = False,
    config: Optional[Dict[str, Any]] = None,
    feature_columns: Optional[Sequence[str]] = None,
    dataset_name: Optional[str] = None,
) -> QuantileBundle:
    """Fit a quantile regressor with XGBoost preferred and sklearn fallback.

    When ``feature_columns`` and ``dataset_name`` are provided and the
    config carries an ``xgboost.monotone_constraints`` block, the XGBoost
    quantile learner inherits the same hemisphere-appropriate sign
    constraints as ``MonotoneXGB``. Non-crossing of ``[p10, p50, p90]``
    is enforced post-hoc in :meth:`QuantileBundle.predict`.
    """
    quantiles = list(quantiles or DEFAULT_QUANTILES)
    cfg = (config or {}).get("quantile", {}) or {}
    n_estimators = int(cfg.get("n_estimators", 200))
    max_depth = int(cfg.get("max_depth", 5))
    learning_rate = float(cfg.get("learning_rate", 0.1))
    n_jobs = int(cfg.get("n_jobs", 1))

    mono_str: Optional[str] = None
    if feature_columns is not None and dataset_name is not None:
        sign_map = _hemisphere_sign_map(config, dataset_name)
        if sign_map:
            mono_tuple = build_monotone_constraint_tuple(feature_columns, sign_map)
            if any(s != 0 for s in mono_tuple):
                mono_str = "(" + ",".join(str(s) for s in mono_tuple) + ")"
                logger.info(
                    "Quantile XGBoost: applying monotone_constraints (%d/%d features) for %s.",
                    sum(1 for s in mono_tuple if s != 0), len(mono_tuple), dataset_name,
                )

    if xgb is not None:
        try:
            return _fit_xgb_quantile(
                x_train, y_train, quantiles,
                use_gpu=use_gpu,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                n_jobs=n_jobs,
                monotone_constraints=mono_str,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "XGBoost quantile fit failed (%s); falling back to sklearn GradientBoosting.",
                exc,
            )
    return _fit_sklearn_quantile(
        x_train, y_train, quantiles,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
    )


def quantile_pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: List[float],
) -> Dict[str, float]:
    """Pinball loss per quantile and overall coverage statistics."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred)
    metrics: Dict[str, float] = {}
    for j, q in enumerate(quantiles):
        diff = y_true - y_pred[:, j]
        loss = np.where(diff >= 0, q * diff, (q - 1.0) * diff)
        metrics[f"pinball_q{int(q * 100):02d}"] = float(np.mean(loss))
    if y_pred.shape[1] >= 2:
        lo, hi = y_pred[:, 0], y_pred[:, -1]
        coverage = float(np.mean((y_true >= lo) & (y_true <= hi)))
        metrics["coverage_p10_p90"] = coverage
        metrics["interval_width_mean"] = float(np.mean(hi - lo))
    return metrics
