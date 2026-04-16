"""Model specifications and hyperparameter grids."""

from __future__ import annotations

from typing import List, Tuple

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = None
    XGBRegressor = None


def regression_model_specs(random_state: int = 42, use_gpu: bool = False) -> List[Tuple]:
    specs = [
        ("Ridge", Ridge(max_iter=10000), {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0]}, "grid"),
        ("Lasso", Lasso(max_iter=10000), {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0]}, "grid"),
        (
            "RandomForest",
            RandomForestRegressor(n_jobs=-1, random_state=random_state),
            {"n_estimators": [100, 200], "max_depth": [10, 20], "min_samples_leaf": [3, 5]},
            "random",
        ),
    ]
    if XGBRegressor is not None:
        xgb_params = {"n_jobs": -1, "random_state": random_state}
        if use_gpu:
            xgb_params.update({"tree_method": "gpu_hist", "device": "cuda"})
        specs.append((
            "XGBoost",
            XGBRegressor(**xgb_params),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]},
            "random",
        ))
    return specs


def classification_model_specs(random_state: int = 42, use_gpu: bool = False) -> List[Tuple]:
    specs = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=10000),
            {"C": [0.01, 0.1, 1.0, 10.0]},
            "grid",
        ),
        (
            "RandomForest",
            RandomForestClassifier(n_jobs=-1, random_state=random_state),
            {"n_estimators": [100, 200], "max_depth": [10, 20], "min_samples_leaf": [3, 5]},
            "random",
        ),
        ("DecisionTree", DecisionTreeClassifier(random_state=random_state), {"max_depth": [8, 12, 16]}, "grid"),
    ]
    if XGBClassifier is not None:
        xgb_params = {
            "n_jobs": -1,
            "random_state": random_state,
            "eval_metric": "mlogloss",
            "use_label_encoder": False,
        }
        if use_gpu:
            xgb_params.update({"tree_method": "gpu_hist", "device": "cuda"})
        specs.append((
            "XGBoost",
            XGBClassifier(**xgb_params),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]},
            "random",
        ))
    return specs
