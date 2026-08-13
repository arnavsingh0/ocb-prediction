"""Model specifications and hyperparameter grids.

Grids are built from a config-dict (``search.*`` keys) so a fast mode can
shrink them without code changes. XGBoost honors SLURM_CPUS_PER_TASK so CPU
fallback does not oversubscribe. RF estimators are created with ``n_jobs=1``
because they are wrapped in ``GridSearchCV(n_jobs=-1)`` in train.py; nesting
``n_jobs=-1`` inside ``n_jobs=-1`` oversubscribes the allocated CPU budget.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = None
    XGBRegressor = None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# XGBoost monotone-constraint helpers
# ---------------------------------------------------------------------------
def build_monotone_constraint_tuple(
    feature_columns: Sequence[str],
    sign_map: Dict[str, int],
) -> Tuple[int, ...]:
    """Translate a feature-name-keyed sign map into an XGBoost-friendly tuple.

    Any feature in ``feature_columns`` that is NOT present in ``sign_map`` is
    assigned a sign of 0 (no constraint). Lagged variants such as
    ``Newell_Coupling_lag_30min`` inherit the sign of their parent feature
    (``Newell_Coupling``) automatically via prefix-match.
    """
    def _sign_for(name: str) -> int:
        if name in sign_map:
            return int(sign_map[name])
        # Fall back to prefix match for lagged / running-mean variants.
        for key, sign in sign_map.items():
            if name.startswith(key):
                return int(sign)
        return 0

    return tuple(_sign_for(c) for c in feature_columns)


def _hemisphere_sign_map(cfg: Optional[Dict[str, Any]], dataset_name: Optional[str]) -> Dict[str, int]:
    """Select the hemisphere-appropriate sign map from
    ``xgboost.monotone_constraints`` in the config.

    The config is expected to have the shape::

        xgboost:
          monotone_constraints:
            north: { Newell_Coupling: -1, 5-M_AE_nT: -1, ... }
            south: { Newell_Coupling: +1, ... }

    Global sectors (``global_north`` / ``global_south``) use the hemisphere of
    their suffix. If the dataset name cannot be classified, an empty map is
    returned (no constraints).
    """
    if not cfg or not dataset_name:
        return {}
    xgb_cfg = dict(cfg.get("xgboost", {}) or {})
    mc = dict(xgb_cfg.get("monotone_constraints", {}) or {})
    if not mc:
        return {}
    if dataset_name.endswith("_north"):
        return dict(mc.get("north", {}) or {})
    if dataset_name.endswith("_south"):
        return dict(mc.get("south", {}) or {})
    return {}


def _search_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not cfg:
        return {}
    return dict(cfg.get("search", {}) or {})


def _xgb_cpu_count() -> int:
    try:
        return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    except (TypeError, ValueError):
        return 1


def regression_model_specs(
    random_state: int = 42,
    use_gpu: bool = False,
    config: Optional[Dict[str, Any]] = None,
    feature_columns: Optional[Sequence[str]] = None,
    dataset_name: Optional[str] = None,
) -> List[Tuple[str, object, Dict[str, List], str]]:
    search = _search_cfg(config)
    ridge_alphas = search.get("ridge_alphas", [0.001, 0.01, 0.1, 1.0, 10.0])
    lasso_alphas = search.get("lasso_alphas", [0.001, 0.01, 0.1, 1.0, 10.0])
    rf_n_estimators = search.get("rf_n_estimators", [100, 200])
    rf_max_depth = search.get("rf_max_depth", [10, 20])
    rf_min_samples_leaf = search.get("rf_min_samples_leaf", [3, 5])
    xgb_n_estimators = search.get("xgb_n_estimators", [100, 200])
    xgb_learning_rate = search.get("xgb_learning_rate", [0.05, 0.1])
    xgb_max_depth = search.get("xgb_max_depth", [4, 6])

    specs: List[Tuple[str, object, Dict[str, List], str]] = [
        ("Ridge", Ridge(max_iter=10000), {"alpha": ridge_alphas}, "grid"),
        ("Lasso", Lasso(max_iter=10000), {"alpha": lasso_alphas}, "grid"),
        (
            "RandomForest",
            RandomForestRegressor(n_jobs=1, random_state=random_state),
            {
                "n_estimators": rf_n_estimators,
                "max_depth": rf_max_depth,
                "min_samples_leaf": rf_min_samples_leaf,
            },
            "random",
        ),
    ]
    if XGBRegressor is not None:
        xgb_params: Dict[str, Any] = {
            "n_jobs": _xgb_cpu_count(),
            "random_state": random_state,
            "enable_categorical": False,
        }
        if use_gpu:
            xgb_params.update({"tree_method": "hist", "device": "cuda"})
        else:
            xgb_params.update({"tree_method": "hist"})
        specs.append((
            "XGBoost",
            XGBRegressor(**xgb_params),
            {
                "n_estimators": xgb_n_estimators,
                "learning_rate": xgb_learning_rate,
                "max_depth": xgb_max_depth,
            },
            "random",
        ))

        # Physics-informed variant: XGBoost with hemisphere-appropriate
        # sign constraints on the principal magnetospheric drivers. Only
        # registered when configs/default.yaml specifies the signs, the
        # caller provides ``feature_columns``, and the sector hemisphere
        # can be resolved.
        sign_map = _hemisphere_sign_map(config, dataset_name)
        if sign_map and feature_columns is not None:
            mono_tuple = build_monotone_constraint_tuple(feature_columns, sign_map)
            n_constraints = sum(1 for s in mono_tuple if s != 0)
            if n_constraints > 0:
                mono_params = dict(xgb_params)
                mono_params["monotone_constraints"] = "(" + ",".join(str(s) for s in mono_tuple) + ")"
                logger.info(
                    "MonotoneXGB: %d/%d features constrained for %s (signs=%s).",
                    n_constraints, len(mono_tuple), dataset_name, sign_map,
                )
                specs.append((
                    "MonotoneXGB",
                    XGBRegressor(**mono_params),
                    {
                        "n_estimators": xgb_n_estimators,
                        "learning_rate": xgb_learning_rate,
                        "max_depth": xgb_max_depth,
                    },
                    "random",
                ))
    return specs


def classification_model_specs(
    random_state: int = 42,
    use_gpu: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, object, Dict[str, List], str]]:
    search = _search_cfg(config)
    lr_C = search.get("logreg_C", [0.01, 0.1, 1.0, 10.0])
    rf_n_estimators = search.get("rf_n_estimators", [100, 200])
    rf_max_depth = search.get("rf_max_depth", [10, 20])
    rf_min_samples_leaf = search.get("rf_min_samples_leaf", [3, 5])
    dt_max_depth = search.get("dt_max_depth", [8, 12, 16])
    xgb_n_estimators = search.get("xgb_n_estimators", [100, 200])
    xgb_learning_rate = search.get("xgb_learning_rate", [0.05, 0.1])
    xgb_max_depth = search.get("xgb_max_depth", [4, 6])

    specs: List[Tuple[str, object, Dict[str, List], str]] = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=10000, class_weight="balanced"),
            {"C": lr_C},
            "grid",
        ),
        (
            "RandomForest",
            RandomForestClassifier(n_jobs=1, random_state=random_state, class_weight="balanced"),
            {
                "n_estimators": rf_n_estimators,
                "max_depth": rf_max_depth,
                "min_samples_leaf": rf_min_samples_leaf,
            },
            "random",
        ),
        (
            "DecisionTree",
            DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
            {"max_depth": dt_max_depth},
            "grid",
        ),
    ]
    if XGBClassifier is not None:
        xgb_params: Dict[str, Any] = {
            "n_jobs": _xgb_cpu_count(),
            "random_state": random_state,
            "eval_metric": "mlogloss",
            "use_label_encoder": False,
            "enable_categorical": False,
        }
        if use_gpu:
            xgb_params.update({"tree_method": "hist", "device": "cuda"})
        else:
            xgb_params.update({"tree_method": "hist"})
        specs.append((
            "XGBoost",
            XGBClassifier(**xgb_params),
            {
                "n_estimators": xgb_n_estimators,
                "learning_rate": xgb_learning_rate,
                "max_depth": xgb_max_depth,
            },
            "random",
        ))
    return specs
