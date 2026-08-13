"""Training loop, hyperparameter search, and model persistence.

All aggregate result tables are written per-dataset (e.g.
``regression_performance_{dataset}.csv``) so parallel SLURM array tasks cannot
race. ``scripts/compile_results`` concatenates the shards into the canonical
``regression_performance_table.csv`` filename after training completes.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neural_network import MLPRegressor

from ocb import (
    DATASET_NAMES,
    REGRESSION_TARGET,
    build_classification_targets,
    get_numeric_feature_columns,
    safe_predict_proba,
)
from ocb.data.loading import load_combined_processed_dataset, prepare_feature_matrices
from ocb.data.splits import (
    TemporalSplitConfig,
    apply_temporal_split,
    build_blocked_time_series_folds,
    default_temporal_split_config,
)
from ocb.evaluation.calibration import (
    binary_calibration_frame,
    binary_curve_frames,
    calibrate_classifier,
    select_best_calibration,
    tune_decision_threshold,
)
from ocb.evaluation.diagnostics import (
    activity_breakdown,
    block_bootstrap_metric_ci,
    bootstrap_metric_ci,
    residual_frame,
)
from ocb.evaluation.metrics import classification_metrics, regression_metrics
from ocb.evaluation.overfitting import overfit_table
from ocb.models.bayesian_ridge import BayesRidgeSigned
from ocb.models.registry import (
    _hemisphere_sign_map,
    classification_model_specs,
    regression_model_specs,
)
from ocb.models.residual import ResidualRegressor
from ocb.models.stacking import build_stacking_regressor
from ocb.visualization.figures import plot_confusion_matrix, plot_regression_diagnostics

try:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.losses import Huber
    from tensorflow.keras.models import Sequential
except Exception:
    tf = None
    Sequential = None
    Dense = None
    Input = None
    Huber = None
    EarlyStopping = None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data bundle + helpers
# ---------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    name: str
    full_df: pd.DataFrame
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    cv_folds: List[Tuple[np.ndarray, np.ndarray]]


def _split_cfg_from(cfg: Optional[Dict[str, Any]]):
    cfg = cfg or {}
    defaults = default_temporal_split_config()
    sc = cfg.get("split_config", {}) or {}
    cv_splits = int(sc.get("cv_splits", defaults.cv_splits))
    gap_hours = int(sc.get("gap_hours", defaults.gap_hours))
    return cv_splits, gap_hours


def _resolve_split_config(cfg: Optional[Dict[str, Any]]):
    """Build a :class:`TemporalSplitConfig` honoring YAML overrides.

    Previously the bundle loader hardcoded :func:`default_temporal_split_config`,
    which meant any ``split_config`` knob in ``configs/*.yaml`` was silently
    ignored. We now thread every tunable through so changing the YAML actually
    moves the train/val/test windows.
    """
    defaults = default_temporal_split_config()
    sc = (cfg or {}).get("split_config", {}) or {}
    return TemporalSplitConfig(
        train_start=str(sc.get("train_start", defaults.train_start)),
        train_end=str(sc.get("train_end", defaults.train_end)),
        val_start=str(sc.get("val_start", defaults.val_start)),
        val_end=str(sc.get("val_end", defaults.val_end)),
        test_start=str(sc.get("test_start", defaults.test_start)),
        test_end=str(sc.get("test_end", defaults.test_end)),
        gap_hours=int(sc.get("gap_hours", defaults.gap_hours)),
        cv_splits=int(sc.get("cv_splits", defaults.cv_splits)),
        random_state=int(sc.get("random_state", defaults.random_state)),
    )


def load_dataset_bundle(
    base_dir: Path,
    dataset_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> DatasetBundle:
    full_df = load_combined_processed_dataset(base_dir, dataset_name)
    split_cfg = _resolve_split_config(config)
    split_indices = apply_temporal_split(full_df, split_cfg)
    train_df = full_df.iloc[split_indices["train_idx"]].reset_index(drop=True)
    val_df = full_df.iloc[split_indices["val_idx"]].reset_index(drop=True)
    test_df = full_df.iloc[split_indices["test_idx"]].reset_index(drop=True)
    cv_folds = build_blocked_time_series_folds(
        train_df,
        train_idx=np.arange(len(train_df)),
        gap_hours=split_cfg.gap_hours,
        n_splits=split_cfg.cv_splits,
    )
    return DatasetBundle(
        name=dataset_name,
        full_df=full_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_idx=split_indices["train_idx"],
        val_idx=split_indices["val_idx"],
        test_idx=split_indices["test_idx"],
        cv_folds=cv_folds,
    )


def ensure_output_dirs(base_dir: Path) -> None:
    for d in ("outputs/results", "outputs/figures", "outputs/models", "configs"):
        (base_dir / d).mkdir(exist_ok=True, parents=True)


def _n_cpus_per_task() -> int:
    try:
        return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    except (TypeError, ValueError):
        return 1


def run_search(
    estimator,
    param_grid,
    search_kind: str,
    cv,
    scoring: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = 4,
    random_state: int = 42,
):
    if search_kind == "random":
        # Cap iterations by config or parameter count.
        candidate_count = 1
        for values in param_grid.values():
            candidate_count *= max(1, len(values))
        iters = min(n_iter, candidate_count)
        search = RandomizedSearchCV(
            estimator,
            param_grid,
            n_iter=max(1, iters),
            cv=cv,
            scoring=scoring,
            n_jobs=_n_cpus_per_task(),
            random_state=random_state,
        )
    else:
        search = GridSearchCV(
            estimator,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=_n_cpus_per_task(),
        )
    search.fit(x_train, y_train)
    return search


def persistence_predictions(train_values: np.ndarray, test_values: np.ndarray) -> np.ndarray:
    shifted = np.empty_like(test_values, dtype=float)
    shifted[0] = train_values[-1] if len(train_values) else np.nan
    if len(test_values) > 1:
        shifted[1:] = test_values[:-1]
    return shifted


def persistence_class_predictions(train_labels: np.ndarray, test_labels: np.ndarray) -> np.ndarray:
    shifted = np.empty_like(test_labels)
    shifted[0] = train_labels[-1] if len(train_labels) else 0
    if len(test_labels) > 1:
        shifted[1:] = test_labels[:-1]
    return shifted


def save_prediction_csv(path: Path, datetimes: pd.Series, actual: np.ndarray, predicted: np.ndarray) -> None:
    pd.DataFrame({
        "datetime": pd.to_datetime(datetimes, format="mixed"),
        "actual": actual,
        "predicted": predicted,
    }).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Keras Huber (GPU only by default, guarded by config)
# ---------------------------------------------------------------------------


def _tf_has_gpu() -> bool:
    if tf is None:
        return False
    try:
        return bool(tf.config.list_physical_devices("GPU"))
    except Exception:
        return False


def maybe_train_keras_huber(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    use_gpu: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[str, object, np.ndarray]]:
    cfg = config or {}
    train_cfg = cfg.get("training", {}) or {}
    if not train_cfg.get("enable_keras_huber", True):
        logger.info("Keras Huber disabled by config.")
        return None
    if Sequential is None or Dense is None or Huber is None or EarlyStopping is None:
        return None
    # Only bother when a GPU is visible unless caller explicitly allowed CPU.
    if not _tf_has_gpu() and not train_cfg.get("keras_huber_allow_cpu", False):
        logger.info("Skipping Keras Huber: no TF GPU visible and keras_huber_allow_cpu=false.")
        return None
    tf.random.set_seed(42)
    model = Sequential([
        Input(shape=(x_train.shape[1],)),
        Dense(256, activation="relu"),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss=Huber(delta=1.0))
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=int(train_cfg.get("keras_huber_epochs", 100)),
        batch_size=int(train_cfg.get("keras_huber_batch_size", 1024)),
        callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
        verbose=0,
    )
    predictions = model.predict(x_val, verbose=0).flatten()
    return ("MLP_Huber", model, predictions)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def _bootstrap_cfg(cfg: Optional[Dict[str, Any]]) -> Tuple[bool, int]:
    cfg = cfg or {}
    bs = cfg.get("bootstrap", {}) or {}
    enabled = bool(bs.get("enabled", True))
    n = int(bs.get("n_resamples", 1000))
    return enabled, n


def _training_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return (cfg or {}).get("training", {}) or {}


def run_regression_experiments(
    base_dir: Path,
    dataset_names: Sequence[str] = DATASET_NAMES,
    use_gpu: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_output_dirs(base_dir)
    cfg = config or {}
    bs_enabled, n_resamples = _bootstrap_cfg(cfg)
    train_cfg = _training_cfg(cfg)
    enable_mlp_scikit = bool(train_cfg.get("enable_mlp_scikit", True))
    enable_search_models = bool(train_cfg.get("enable_search_models", True))
    xgb_n_iter = int((cfg.get("search", {}) or {}).get("xgb_n_iter", 4))

    for dataset_name in dataset_names:
        logger.info("Regression: %s", dataset_name)
        bundle = load_dataset_bundle(base_dir, dataset_name, config=cfg)
        feature_columns = get_numeric_feature_columns(bundle.full_df)
        prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, feature_columns)
        y_train_raw = bundle.train_df[REGRESSION_TARGET].to_numpy()
        y_val_raw = bundle.val_df[REGRESSION_TARGET].to_numpy()
        y_test_raw = bundle.test_df[REGRESSION_TARGET].to_numpy()
        # Phase D: optional target transform. ``abs`` models ``|ocb_mlat|`` and
        # re-attaches the hemisphere sign at predict time. This can be useful
        # for southern-hemisphere models where the ocb_mlat distribution is
        # bimodal. Default behaviour is unchanged (``none``).
        target_transform = str(train_cfg.get("regression_target_transform", "none")).lower()
        hemi_sign_train = np.sign(y_train_raw)
        hemi_sign_val = np.sign(y_val_raw)
        hemi_sign_test = np.sign(y_test_raw)
        hemi_sign_train[hemi_sign_train == 0] = 1.0
        hemi_sign_val[hemi_sign_val == 0] = 1.0
        hemi_sign_test[hemi_sign_test == 0] = 1.0
        if target_transform == "abs":
            y_train = np.abs(y_train_raw)
            y_val = np.abs(y_val_raw)
            y_test = np.abs(y_test_raw)
        else:
            y_train, y_val, y_test = y_train_raw, y_val_raw, y_test_raw
        clim_pred = np.full(len(y_test), y_train.mean())

        all_results: List[Dict[str, Any]] = []
        activity_rows: List[pd.DataFrame] = []
        bootstrap_rows: List[Dict[str, Any]] = []
        overfit_rows: List[Dict[str, Any]] = []
        hp_registry: Dict[str, Any] = {dataset_name: {}}

        baselines: List[Tuple[str, Optional[object], np.ndarray]] = []
        baselines.append(("Persistence", None, persistence_predictions(y_train, y_test)))
        baselines.append(("Climatology", None, clim_pred))
        lr = LinearRegression()
        lr.fit(prepared.x_train, y_train)
        baselines.append(("LinearRegression", lr, lr.predict(prepared.x_test)))
        if "Newell_Coupling" in feature_columns:
            nc_idx = feature_columns.index("Newell_Coupling")
            nc = LinearRegression()
            nc.fit(prepared.x_train[:, [nc_idx]], y_train)
            baselines.append(("NewellOnly", nc, nc.predict(prepared.x_test[:, [nc_idx]])))
        # Track baselines that have a fitted estimator we can re-call .predict on.
        for mn, est, _ in baselines:
            if est is None:
                continue
            x_tr = prepared.x_train
            x_va = prepared.x_val
            x_te = prepared.x_test
            if mn == "NewellOnly" and "Newell_Coupling" in feature_columns:
                idx = feature_columns.index("Newell_Coupling")
                x_tr = prepared.x_train[:, [idx]]
                x_va = prepared.x_val[:, [idx]]
                x_te = prepared.x_test[:, [idx]]
            of = overfit_table(est, x_tr, y_train, x_va, y_val, x_te, y_test)
            overfit_rows.append({"model": mn, "sector": dataset_name, **of})

        for mn, _, preds in baselines:
            metrics = regression_metrics(y_test, preds, climatology_prediction=clim_pred)
            save_prediction_csv(
                base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_{mn}.csv",
                bundle.test_df["datetime"], y_test, preds,
            )
            all_results.append({"model": mn, "sector": dataset_name, **metrics, "best_params": "baseline"})
            act = activity_breakdown(bundle.test_df, y_test, preds, task="regression")
            if not act.empty:
                act["model"], act["sector"] = mn, dataset_name
                activity_rows.append(act)
            if mn == "Persistence":
                pred_df = residual_frame(bundle.test_df["datetime"], y_test, preds)
                plot_regression_diagnostics(
                    base_dir / "outputs" / "figures" / f"fig05_residual_persistence_{dataset_name}.png",
                    pred_df, f"Persistence residuals ({dataset_name})",
                )

        best_ml_name: Optional[str] = None
        best_ml_preds: Optional[np.ndarray] = None
        best_ml_rmse = float("inf")

        search_specs = (
            regression_model_specs(
                use_gpu=use_gpu,
                config=cfg,
                feature_columns=feature_columns,
                dataset_name=dataset_name,
            )
            if enable_search_models
            else []
        )
        for mn, estimator, grid, sk in search_specs:
            search = run_search(
                estimator, grid, sk, bundle.cv_folds,
                "neg_root_mean_squared_error", prepared.x_train, y_train,
                n_iter=xgb_n_iter if mn == "XGBoost" else max(xgb_n_iter, 4),
            )
            best = search.best_estimator_
            hp_registry[dataset_name][mn] = search.best_params_
            preds = best.predict(prepared.x_test)
            metrics = regression_metrics(y_test, preds, climatology_prediction=clim_pred)
            save_prediction_csv(
                base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_{mn}.csv",
                bundle.test_df["datetime"], y_test, preds,
            )
            with open(base_dir / "outputs" / "models" / f"{mn.lower()}_reg_{dataset_name}.pkl", "wb") as f:
                pickle.dump(best, f)
            all_results.append({"model": mn, "sector": dataset_name, **metrics, "best_params": json.dumps(search.best_params_, default=str)})
            of = overfit_table(best, prepared.x_train, y_train, prepared.x_val, y_val, prepared.x_test, y_test)
            overfit_rows.append({"model": mn, "sector": dataset_name, **of})
            act = activity_breakdown(bundle.test_df, y_test, preds, task="regression")
            if not act.empty:
                act["model"], act["sector"] = mn, dataset_name
                activity_rows.append(act)
            if metrics["RMSE"] < best_ml_rmse:
                best_ml_rmse = metrics["RMSE"]
                best_ml_name = mn
                best_ml_preds = preds

        if enable_mlp_scikit:
            # Phase D: regularized MLP with early stopping. The unregularized
            # default produced 0.4+ gap_relative on 4/6 sectors; alpha=1e-3
            # plus early_stopping pulls that back toward the tree-model range.
            mlp = MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu", solver="adam",
                alpha=float(train_cfg.get("mlp_scikit_alpha", 1e-3)),
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=15,
                max_iter=int(train_cfg.get("mlp_scikit_max_iter", 2000)),
                random_state=42,
            )
            mlp.fit(prepared.x_train, y_train)
            mlp_preds = mlp.predict(prepared.x_test)
            with open(base_dir / "outputs" / "models" / f"mlp_scikit_reg_{dataset_name}.pkl", "wb") as f:
                pickle.dump(mlp, f)
            save_prediction_csv(
                base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_MLP_scikit.csv",
                bundle.test_df["datetime"], y_test, mlp_preds,
            )
            metrics = regression_metrics(y_test, mlp_preds, climatology_prediction=clim_pred)
            all_results.append({"model": "MLP_scikit", "sector": dataset_name, **metrics, "best_params": "fixed"})
            of = overfit_table(mlp, prepared.x_train, y_train, prepared.x_val, y_val, prepared.x_test, y_test)
            overfit_rows.append({"model": "MLP_scikit", "sector": dataset_name, **of})
            if metrics["RMSE"] < best_ml_rmse:
                best_ml_rmse = metrics["RMSE"]
                best_ml_name = "MLP_scikit"
                best_ml_preds = mlp_preds
        else:
            logger.info("MLP_scikit disabled by config.")

        if bool(train_cfg.get("enable_stacking", True)):
            try:
                stack = build_stacking_regressor(bundle.cv_folds, use_gpu=use_gpu)
                stack.fit(prepared.x_train, y_train)
                stack_preds = stack.predict(prepared.x_test)
                with open(base_dir / "outputs" / "models" / f"stack_reg_{dataset_name}.pkl", "wb") as f:
                    pickle.dump(stack, f)
                save_prediction_csv(
                    base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_Stack.csv",
                    bundle.test_df["datetime"], y_test, stack_preds,
                )
                stack_metrics = regression_metrics(y_test, stack_preds, climatology_prediction=clim_pred)
                all_results.append({
                    "model": "Stack", "sector": dataset_name,
                    **stack_metrics, "best_params": "stacked[ridge,rf,xgb]->ridge",
                })
                of = overfit_table(stack, prepared.x_train, y_train,
                                   prepared.x_val, y_val, prepared.x_test, y_test)
                overfit_rows.append({"model": "Stack", "sector": dataset_name, **of})
                act = activity_breakdown(bundle.test_df, y_test, stack_preds, task="regression")
                if not act.empty:
                    act["model"], act["sector"] = "Stack", dataset_name
                    activity_rows.append(act)
                if stack_metrics["RMSE"] < best_ml_rmse:
                    best_ml_rmse = stack_metrics["RMSE"]
                    best_ml_name = "Stack"
                    best_ml_preds = stack_preds
            except Exception as exc:  # noqa: BLE001
                logger.warning("Stacking regressor failed on %s: %s", dataset_name, exc)

        # ------------------------------------------------------------------
        # Physics-informed variants (broad-sense PIML, Willard et al. 2022):
        #   - ResidualRegressor on a frozen NewellOnly physics baseline
        #   - BayesRidgeSigned with hemisphere-appropriate sign projection
        # These are registered alongside the vanilla models so they show up
        # in regression_performance_table.csv and can be directly compared.
        # ------------------------------------------------------------------
        from sklearn.linear_model import Ridge
        try:
            from xgboost import XGBRegressor  # late import so the module still loads w/o xgboost
        except Exception:
            XGBRegressor = None

        newell_idx = feature_columns.index("Newell_Coupling") if "Newell_Coupling" in feature_columns else None
        # Keep a reference to the fitted NewellOnly baseline from earlier.
        nc_phys = None
        for mn, est, _ in baselines:
            if mn == "NewellOnly" and est is not None:
                nc_phys = est
                break

        if newell_idx is not None and nc_phys is not None:
            # Residual-Ridge on top of NewellOnly.
            try:
                res_ridge = ResidualRegressor(
                    base_estimator=Ridge(alpha=1.0, max_iter=10000),
                    phys_model=nc_phys,
                    phys_feature_indices=[newell_idx],
                )
                res_ridge.fit(prepared.x_train, y_train)
                rpreds = res_ridge.predict(prepared.x_test)
                with open(base_dir / "outputs" / "models" / f"residualridge_reg_{dataset_name}.pkl", "wb") as f:
                    pickle.dump(res_ridge, f)
                save_prediction_csv(
                    base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_Residual-Ridge.csv",
                    bundle.test_df["datetime"], y_test, rpreds,
                )
                rmet = regression_metrics(y_test, rpreds, climatology_prediction=clim_pred)
                all_results.append({"model": "Residual-Ridge", "sector": dataset_name, **rmet, "best_params": "physics-hybrid"})
                of = overfit_table(res_ridge, prepared.x_train, y_train,
                                   prepared.x_val, y_val, prepared.x_test, y_test)
                overfit_rows.append({"model": "Residual-Ridge", "sector": dataset_name, **of})
                if rmet["RMSE"] < best_ml_rmse:
                    best_ml_rmse = rmet["RMSE"]
                    best_ml_name = "Residual-Ridge"
                    best_ml_preds = rpreds
            except Exception as exc:  # noqa: BLE001
                logger.warning("Residual-Ridge failed on %s: %s", dataset_name, exc)

            if XGBRegressor is not None:
                try:
                    xgb_params = {
                        "n_jobs": int(os.environ.get("SLURM_CPUS_PER_TASK", "1") or "1"),
                        "random_state": 42,
                        "tree_method": "hist",
                        "n_estimators": 300,
                        "max_depth": 6,
                        "learning_rate": 0.05,
                    }
                    if use_gpu:
                        xgb_params["device"] = "cuda"
                    res_xgb = ResidualRegressor(
                        base_estimator=XGBRegressor(**xgb_params),
                        phys_model=nc_phys,
                        phys_feature_indices=[newell_idx],
                    )
                    res_xgb.fit(prepared.x_train, y_train)
                    rpreds = res_xgb.predict(prepared.x_test)
                    with open(base_dir / "outputs" / "models" / f"residualxgb_reg_{dataset_name}.pkl", "wb") as f:
                        pickle.dump(res_xgb, f)
                    save_prediction_csv(
                        base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_Residual-XGB.csv",
                        bundle.test_df["datetime"], y_test, rpreds,
                    )
                    rmet = regression_metrics(y_test, rpreds, climatology_prediction=clim_pred)
                    all_results.append({"model": "Residual-XGB", "sector": dataset_name, **rmet, "best_params": "physics-hybrid"})
                    of = overfit_table(res_xgb, prepared.x_train, y_train,
                                       prepared.x_val, y_val, prepared.x_test, y_test)
                    overfit_rows.append({"model": "Residual-XGB", "sector": dataset_name, **of})
                    if rmet["RMSE"] < best_ml_rmse:
                        best_ml_rmse = rmet["RMSE"]
                        best_ml_name = "Residual-XGB"
                        best_ml_preds = rpreds
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Residual-XGB failed on %s: %s", dataset_name, exc)

        # BayesRidgeSigned: sign-projected Bayesian Ridge.
        sign_map = _hemisphere_sign_map(cfg, dataset_name)
        if sign_map:
            try:
                brs = BayesRidgeSigned(
                    feature_columns=list(feature_columns),
                    sign_map=sign_map,
                )
                brs.fit(prepared.x_train, y_train)
                bpreds = brs.predict(prepared.x_test)
                with open(base_dir / "outputs" / "models" / f"bayesridge_signed_reg_{dataset_name}.pkl", "wb") as f:
                    pickle.dump(brs, f)
                save_prediction_csv(
                    base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_BayesRidgeSigned.csv",
                    bundle.test_df["datetime"], y_test, bpreds,
                )
                bmet = regression_metrics(y_test, bpreds, climatology_prediction=clim_pred)
                all_results.append({"model": "BayesRidgeSigned", "sector": dataset_name, **bmet, "best_params": f"sign_map={sign_map}"})
                of = overfit_table(brs, prepared.x_train, y_train,
                                   prepared.x_val, y_val, prepared.x_test, y_test)
                overfit_rows.append({"model": "BayesRidgeSigned", "sector": dataset_name, **of})
                if bmet["RMSE"] < best_ml_rmse:
                    best_ml_rmse = bmet["RMSE"]
                    best_ml_name = "BayesRidgeSigned"
                    best_ml_preds = bpreds
            except Exception as exc:  # noqa: BLE001
                logger.warning("BayesRidgeSigned failed on %s: %s", dataset_name, exc)

        keras_result = maybe_train_keras_huber(
            prepared.x_train, y_train, prepared.x_val, y_val, use_gpu=use_gpu, config=cfg,
        )
        if keras_result is not None:
            mn, keras_model, _ = keras_result
            raw_test_preds = keras_model.predict(prepared.x_test, verbose=0).flatten()
            # Guard against runaway extrapolation on out-of-distribution test
            # rows (observed on nightside_south / global_south where test RMSE
            # was 5-6 orders of magnitude larger than train). We clip to the
            # training-target range plus 4 std on each side; if more than 5%
            # of predictions are clipped, log a warning and surface a flag.
            y_train_min = float(np.min(y_train))
            y_train_max = float(np.max(y_train))
            y_train_std = float(np.std(y_train))
            lo = y_train_min - 4.0 * y_train_std
            hi = y_train_max + 4.0 * y_train_std
            n_clip = int(np.sum((raw_test_preds < lo) | (raw_test_preds > hi)))
            if n_clip > 0:
                clip_frac = n_clip / max(len(raw_test_preds), 1)
                level = logger.warning if clip_frac > 0.05 else logger.info
                level("MLP_Huber/%s: clipped %d of %d test predictions (%.1f%%) "
                      "to [%.2f, %.2f] (train range [%.2f, %.2f])",
                      dataset_name, n_clip, len(raw_test_preds), 100 * clip_frac,
                      lo, hi, y_train_min, y_train_max)
            test_preds = np.clip(raw_test_preds, lo, hi)
            keras_model.save(base_dir / "outputs" / "models" / f"mlp_huber_reg_{dataset_name}.keras")
            save_prediction_csv(
                base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_{mn}.csv",
                bundle.test_df["datetime"], y_test, test_preds,
            )
            metrics = regression_metrics(y_test, test_preds, climatology_prediction=clim_pred)
            all_results.append({"model": mn, "sector": dataset_name, **metrics, "best_params": "fixed"})
            # Keras models don't expose sklearn's predict signature directly; wrap in a tiny shim.
            class _KerasShim:
                def __init__(self, m):
                    self._m = m
                def predict(self, x):
                    return self._m.predict(x, verbose=0).flatten()
            of = overfit_table(_KerasShim(keras_model), prepared.x_train, y_train,
                                prepared.x_val, y_val, prepared.x_test, y_test)
            overfit_rows.append({"model": mn, "sector": dataset_name, **of})
            if metrics["RMSE"] < best_ml_rmse:
                best_ml_rmse = metrics["RMSE"]
                best_ml_name = mn
                best_ml_preds = test_preds

        # ------------------------------------------------------------------
        # Strict-sense PIML: ECPC-constrained Keras MLP
        # ------------------------------------------------------------------
        if bool(train_cfg.get("enable_piml_ecpc", True)) and _tf_has_gpu():
            try:
                from ocb.models.piml import ECPCConstrainedMLP, ECPCConstrainedMLPConfig
                piml_cfg = ECPCConstrainedMLPConfig(
                    feature_columns=list(feature_columns),
                    hidden_sizes=tuple(train_cfg.get("piml_hidden", [128, 64, 32])),
                    lambda_physics=float(train_cfg.get("piml_lambda", 1e-3)),
                    batch_size=int(train_cfg.get("keras_huber_batch_size", 1024)),
                    epochs=int(train_cfg.get("piml_epochs", 60)),
                    learning_rate=float(train_cfg.get("piml_lr", 1e-3)),
                )
                piml = ECPCConstrainedMLP(piml_cfg)
                piml.fit(prepared.x_train, y_train, prepared.x_val, y_val)
                piml_preds = piml.predict(prepared.x_test)
                piml_metrics = regression_metrics(y_test, piml_preds, climatology_prediction=clim_pred)
                all_results.append({
                    "model": "PIML_ECPC", "sector": dataset_name,
                    **piml_metrics,
                    "best_params": (f"lambda={piml_cfg.lambda_physics}, "
                                    f"alpha={piml.ecpc_coefficients_['alpha']:.3g}, "
                                    f"beta={piml.ecpc_coefficients_['beta']:.3g}"),
                })
                # Export learned ECPC coefficients for the thesis table.
                import json as _json
                ecpc_path = base_dir / "outputs" / "results" / f"ecpc_coefficients_{dataset_name}.json"
                with open(ecpc_path, "w") as f:
                    _json.dump({
                        "sector": dataset_name,
                        "lambda_physics": piml_cfg.lambda_physics,
                        **piml.ecpc_coefficients_,
                        "history": piml.history_,
                    }, f, indent=2, default=str)
                save_prediction_csv(
                    base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_PIML_ECPC.csv",
                    bundle.test_df["datetime"], y_test, piml_preds,
                )
                # Save Keras weights.
                piml.model_.save(base_dir / "outputs" / "models" / f"piml_ecpc_{dataset_name}.keras")
                class _PimlShim:
                    def __init__(self, p):
                        self._p = p
                    def predict(self, x):
                        return self._p.predict(x)
                of = overfit_table(_PimlShim(piml), prepared.x_train, y_train,
                                   prepared.x_val, y_val, prepared.x_test, y_test)
                overfit_rows.append({"model": "PIML_ECPC", "sector": dataset_name, **of})
                if piml_metrics["RMSE"] < best_ml_rmse:
                    best_ml_rmse = piml_metrics["RMSE"]
                    best_ml_name = "PIML_ECPC"
                    best_ml_preds = piml_preds
            except Exception as exc:  # noqa: BLE001
                logger.warning("PIML_ECPC failed on %s: %s", dataset_name, exc)
        else:
            logger.info("PIML_ECPC skipped (disabled or no GPU).")

        # Bootstrap only for a small set: Persistence, Climatology, and best ML.
        if bs_enabled:
            boot_targets: List[Tuple[str, np.ndarray]] = []
            for mn, _, preds in baselines:
                if mn in ("Persistence", "Climatology"):
                    boot_targets.append((mn, preds))
            if best_ml_name is not None and best_ml_preds is not None:
                boot_targets.append((best_ml_name, best_ml_preds))
            for mn, preds in boot_targets:
                for metric_name, fn in [
                    ("RMSE", lambda yt, yp: float(np.sqrt(mean_squared_error(yt, yp)))),
                    ("MAE", lambda yt, yp: float(np.mean(np.abs(yt - yp)))),
                ]:
                    ci = bootstrap_metric_ci(y_test, preds, fn, n_bootstrap=n_resamples)
                    bootstrap_rows.append({
                        "task": "regression", "model": mn, "sector": dataset_name,
                        "metric": metric_name, **ci,
                    })

        # Sharded outputs (one set per dataset) — safe for parallel array tasks.
        out = base_dir / "outputs" / "results"
        pd.DataFrame(all_results).to_csv(out / f"regression_performance_{dataset_name}.csv", index=False)
        if activity_rows:
            pd.concat(activity_rows, ignore_index=True).to_csv(
                out / f"regression_activity_breakdown_{dataset_name}.csv", index=False,
            )
        if bootstrap_rows:
            pd.DataFrame(bootstrap_rows).to_csv(
                out / f"bootstrap_ci_regression_{dataset_name}.csv", index=False,
            )
        if overfit_rows:
            pd.DataFrame(overfit_rows).to_csv(
                out / f"overfit_diagnostics_regression_{dataset_name}.csv", index=False,
            )
        with open(base_dir / "configs" / f"best_regression_hyperparameters_{dataset_name}.json", "w") as f:
            json.dump(hp_registry, f, indent=2, default=str)

        # Best-model residual panel — the Persistence variant is saved above
        # with a ``_persistence_`` suffix. This replaces the former single
        # ``fig05_residual_{sector}.png`` so the thesis sees residuals for the
        # model we actually recommend.
        if best_ml_preds is not None and best_ml_name is not None:
            try:
                best_frame = residual_frame(bundle.test_df["datetime"], y_test, best_ml_preds)
                plot_regression_diagnostics(
                    base_dir / "outputs" / "figures" / f"fig05_residual_{dataset_name}.png",
                    best_frame, f"Residuals — {best_ml_name} ({dataset_name})",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Best-model residual plot failed for %s: %s", dataset_name, exc)

        # Reproducibility sidecar: the exact leak-free feature list used for
        # this sector. Useful for audits and for the thesis appendix.
        try:
            sidecar = base_dir / "outputs" / "results" / f"feature_columns_used_{dataset_name}.txt"
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            with open(sidecar, "w") as f:
                f.write(f"# {len(prepared.feature_columns)} feature columns — regression — {dataset_name}\n")
                for c in prepared.feature_columns:
                    f.write(f"{c}\n")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not write feature-columns sidecar for %s: %s", dataset_name, exc)

        logger.info("Regression complete for %s (best ML=%s, RMSE=%.4f).", dataset_name, best_ml_name, best_ml_rmse)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def run_classification_experiments(
    base_dir: Path,
    dataset_names: Sequence[str] = DATASET_NAMES,
    use_gpu: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_output_dirs(base_dir)
    cfg = config or {}
    train_cfg = _training_cfg(cfg)
    enable_search_models = bool(train_cfg.get("enable_search_models", True))
    xgb_n_iter = int((cfg.get("search", {}) or {}).get("xgb_n_iter", 4))

    for dataset_name in dataset_names:
        logger.info("Classification: %s", dataset_name)
        bundle = load_dataset_bundle(base_dir, dataset_name, config=cfg)
        feature_columns = get_numeric_feature_columns(bundle.full_df)
        prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, feature_columns)
        train_tgts, val_tgts, test_tgts, thresholds = build_classification_targets(
            bundle.train_df, bundle.val_df, bundle.test_df,
        )

        all_results: List[Dict[str, Any]] = []
        activity_rows: List[pd.DataFrame] = []
        cal_rows: List[pd.DataFrame] = []
        roc_rows: List[pd.DataFrame] = []
        pr_rows: List[pd.DataFrame] = []
        hp_registry: Dict[str, Any] = {dataset_name: {}}
        best_binary: Dict[str, object] = {}
        best_binary_rf: Dict[str, object] = {}
        best_score = -np.inf
        best_model = None

        for tgt_name in ("binary", "4-bin", "10-bin"):
            y_train, y_val, y_test = train_tgts[tgt_name], val_tgts[tgt_name], test_tgts[tgt_name]
            avg = "binary" if tgt_name == "binary" else "macro"
            majority = int(np.bincount(y_train).argmax())
            persist_pred = persistence_class_predictions(y_train, y_test)
            majority_pred = np.full_like(y_test, majority)

            for mn, preds in [("Persistence", persist_pred), ("Climatology", majority_pred)]:
                metrics = classification_metrics(y_test, preds, average=avg)
                all_results.append({
                    "model": mn, "sector": dataset_name, "target": tgt_name,
                    **metrics, "best_params": "baseline",
                })
                act = activity_breakdown(bundle.test_df, y_test, preds, task="classification")
                if not act.empty:
                    act["model"], act["sector"], act["target"] = mn, dataset_name, tgt_name
                    activity_rows.append(act)

            lr_model = LogisticRegression(max_iter=10000)
            lr_model.fit(prepared.x_train, y_train)
            lr_probs = safe_predict_proba(lr_model, prepared.x_test)
            lr_preds = lr_model.predict(prepared.x_test)
            all_results.append({
                "model": "LogRegBaseline", "sector": dataset_name, "target": tgt_name,
                **classification_metrics(y_test, lr_preds, lr_probs, average=avg), "best_params": "fixed",
            })

            if "Newell_Coupling" in feature_columns:
                nc_idx = feature_columns.index("Newell_Coupling")
                nc = LogisticRegression(max_iter=10000)
                nc.fit(prepared.x_train[:, [nc_idx]], y_train)
                nc_probs = safe_predict_proba(nc, prepared.x_test[:, [nc_idx]])
                nc_preds = nc.predict(prepared.x_test[:, [nc_idx]])
                all_results.append({
                    "model": "NewellOnly", "sector": dataset_name, "target": tgt_name,
                    **classification_metrics(y_test, nc_preds, nc_probs, average=avg), "best_params": "fixed",
                })

            cls_specs = classification_model_specs(use_gpu=use_gpu, config=cfg) if enable_search_models else []
            # Compute scale_pos_weight for XGB on binary targets so the gradient
            # boosting objective gets the same class-balance treatment that
            # LogisticRegression and RandomForest now enjoy via class_weight.
            if tgt_name == "binary":
                pos = float(np.sum(y_train == 1))
                neg = float(np.sum(y_train == 0))
                spw = neg / max(pos, 1.0)
            else:
                spw = None
            for mn, estimator, grid, sk in cls_specs:
                if mn == "XGBoost" and spw is not None:
                    try:
                        estimator.set_params(scale_pos_weight=spw)
                    except Exception:  # noqa: BLE001
                        pass
                search = run_search(
                    estimator, grid, sk, bundle.cv_folds,
                    "balanced_accuracy", prepared.x_train, y_train,
                    n_iter=xgb_n_iter if mn == "XGBoost" else max(xgb_n_iter, 4),
                )
                best = search.best_estimator_
                hp_registry[dataset_name].setdefault(tgt_name, {})[mn] = search.best_params_
                probs = safe_predict_proba(best, prepared.x_test)
                preds = best.predict(prepared.x_test)
                metrics = classification_metrics(y_test, preds, probs, average=avg)
                all_results.append({
                    "model": mn, "sector": dataset_name, "target": tgt_name,
                    **metrics, "best_params": json.dumps(search.best_params_, default=str),
                })
                slug = mn.lower()
                with open(base_dir / "outputs" / "models" / f"{slug}_{tgt_name}_{dataset_name}.pkl", "wb") as f:
                    pickle.dump(best, f)
                if mn == "RandomForest":
                    with open(base_dir / "outputs" / "models" / f"rf_{tgt_name}_{dataset_name}.pkl", "wb") as f:
                        pickle.dump(best, f)
                    if tgt_name == "binary":
                        best_binary_rf[dataset_name] = best
                if mn == "LogisticRegression":
                    with open(base_dir / "outputs" / "models" / f"lr_{tgt_name}_{dataset_name}.pkl", "wb") as f:
                        pickle.dump(best, f)
                if tgt_name == "binary":
                    val_preds = best.predict(prepared.x_val)
                    val_score = accuracy_score(y_val, val_preds)
                    if val_score > best_score:
                        best_score = val_score
                        best_model = best
                act = activity_breakdown(bundle.test_df, y_test, preds, probabilities=probs, task="classification")
                if not act.empty:
                    act["model"], act["sector"], act["target"] = mn, dataset_name, tgt_name
                    activity_rows.append(act)

            if tgt_name == "binary" and best_model is not None:
                selection = select_best_calibration(
                    best_model, prepared.x_train, y_train,
                    prepared.x_val, y_val, cv=bundle.cv_folds,
                )
                cal = selection.model
                cal_probs = safe_predict_proba(cal, prepared.x_test)
                cal_preds = cal.predict(prepared.x_test)
                cal_metrics = classification_metrics(y_test, cal_preds, cal_probs, average="binary")
                all_results.append({
                    "model": "CalibratedBinary", "sector": dataset_name, "target": tgt_name,
                    **cal_metrics, "best_params": selection.method,
                })
                # Record which calibrator won and how much Brier score it cost.
                calibration_selection_row = {
                    "sector": dataset_name,
                    "chosen_method": selection.method,
                    "sigmoid_brier_val": selection.sigmoid_brier,
                    "isotonic_brier_val": selection.isotonic_brier,
                }
                pd.DataFrame([calibration_selection_row]).to_csv(
                    base_dir / "outputs" / "results" / f"calibration_selection_{dataset_name}.csv",
                    index=False,
                )

                # Threshold tuning on validation — the 0.5/train-median default
                # is often far from optimal F1/Youden-J under class imbalance.
                val_probs = safe_predict_proba(cal, prepared.x_val)
                if val_probs is not None:
                    tuning = tune_decision_threshold(y_val, val_probs)
                    test_probs_1 = cal_probs[:, 1] if cal_probs.ndim == 2 else cal_probs
                    f1_preds = (test_probs_1 >= tuning["f1_threshold"]).astype(int)
                    j_preds = (test_probs_1 >= tuning["youden_threshold"]).astype(int)
                    tuning_rows = [
                        {
                            "sector": dataset_name,
                            "strategy": "train_median",
                            "threshold": 0.5,
                            **classification_metrics(y_test, cal_preds, cal_probs, average="binary"),
                        },
                        {
                            "sector": dataset_name,
                            "strategy": "f1_max",
                            "threshold": tuning["f1_threshold"],
                            "val_score": tuning["f1_score"],
                            **classification_metrics(y_test, f1_preds, cal_probs, average="binary"),
                        },
                        {
                            "sector": dataset_name,
                            "strategy": "youden_j",
                            "threshold": tuning["youden_threshold"],
                            "val_score": tuning["youden_score"],
                            **classification_metrics(y_test, j_preds, cal_probs, average="binary"),
                        },
                    ]
                    pd.DataFrame(tuning_rows).to_csv(
                        base_dir / "outputs" / "results" / f"threshold_tuning_{dataset_name}.csv",
                        index=False,
                    )

                # Block-bootstrap CIs on the classification metrics. The
                # ``compile_results`` pipeline already expects a file with
                # this exact shard name; previously nothing emitted it.
                try:
                    from sklearn.metrics import balanced_accuracy_score, brier_score_loss as _brier, f1_score as _f1, roc_auc_score as _roc
                    probs_1d = cal_probs[:, 1] if cal_probs.ndim == 2 else cal_probs
                    bootstrap_rows = [
                        {"metric": "F1", **block_bootstrap_metric_ci(y_test, cal_preds, _f1)},
                        {"metric": "BalancedAccuracy", **block_bootstrap_metric_ci(y_test, cal_preds, balanced_accuracy_score)},
                        {"metric": "Brier", **block_bootstrap_metric_ci(y_test, probs_1d, _brier)},
                        {"metric": "ROC_AUC", **block_bootstrap_metric_ci(y_test, probs_1d, _roc)},
                    ]
                    for row in bootstrap_rows:
                        row["sector"] = dataset_name
                    pd.DataFrame(bootstrap_rows).to_csv(
                        base_dir / "outputs" / "results" / f"bootstrap_ci_classification_{dataset_name}.csv",
                        index=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Block bootstrap for classification failed on %s: %s", dataset_name, exc)

                if cal_probs is not None:
                    cdf = binary_calibration_frame(y_test, cal_probs)
                    cdf["sector"] = dataset_name
                    cal_rows.append(cdf)
                    roc_df, pr_df = binary_curve_frames(y_test, cal_probs)
                    roc_df["sector"], pr_df["sector"] = dataset_name, dataset_name
                    roc_rows.append(roc_df)
                    pr_rows.append(pr_df)
                best_binary[dataset_name] = best_model
                cm = np.asarray(cal_metrics["ConfusionMatrix"])
                threshold_deg = float(thresholds.get("median", float("nan"))) if isinstance(thresholds, dict) else float("nan")
                plot_confusion_matrix(
                    base_dir / "outputs" / "figures" / f"fig06_confusion_{dataset_name}.png",
                    cm, f"Binary confusion ({dataset_name})",
                    threshold_deg=threshold_deg,
                    class_names=[f"<{threshold_deg:.1f}\u00b0", f">={threshold_deg:.1f}\u00b0"]
                    if np.isfinite(threshold_deg) else None,
                )

        out = base_dir / "outputs" / "results"
        pd.DataFrame(all_results).to_csv(
            out / f"classification_performance_{dataset_name}.csv", index=False,
        )
        if activity_rows:
            pd.concat(activity_rows, ignore_index=True).to_csv(
                out / f"classification_activity_breakdown_{dataset_name}.csv", index=False,
            )
        if cal_rows:
            pd.concat(cal_rows, ignore_index=True).to_csv(
                out / f"calibration_curves_{dataset_name}.csv", index=False,
            )
        if roc_rows:
            pd.concat(roc_rows, ignore_index=True).to_csv(
                out / f"roc_curves_{dataset_name}.csv", index=False,
            )
        if pr_rows:
            pd.concat(pr_rows, ignore_index=True).to_csv(
                out / f"pr_curves_{dataset_name}.csv", index=False,
            )
        with open(out / f"bin_thresholds_{dataset_name}.json", "w") as f:
            json.dump({dataset_name: thresholds}, f, indent=2, default=str)
        # Surface the per-sector binary threshold as a CSV row for the
        # comparison figure (and for easy inclusion in tables).
        try:
            train_abs = np.abs(bundle.train_df[REGRESSION_TARGET].to_numpy())
            test_abs = np.abs(bundle.test_df[REGRESSION_TARGET].to_numpy())
            threshold_deg = float(thresholds.get("median", float("nan"))) if isinstance(thresholds, dict) else float("nan")
            n_below = int(np.sum(test_abs < threshold_deg)) if np.isfinite(threshold_deg) else 0
            n_above = int(np.sum(test_abs >= threshold_deg)) if np.isfinite(threshold_deg) else 0
            n_tot = max(1, n_below + n_above)
            pd.DataFrame([{
                "sector": dataset_name,
                "threshold_deg": threshold_deg,
                "n_below": n_below,
                "n_above": n_above,
                "fraction_above": n_above / n_tot,
                "n_train": int(len(train_abs)),
                "n_test": int(len(test_abs)),
            }]).to_csv(out / f"binary_thresholds_{dataset_name}.csv", index=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not write binary_thresholds shard for %s: %s", dataset_name, exc)
        with open(base_dir / "configs" / f"best_classification_hyperparameters_{dataset_name}.json", "w") as f:
            json.dump(hp_registry, f, indent=2, default=str)
        for dn, m in best_binary.items():
            with open(base_dir / "outputs" / "models" / f"best_binary_{dn}.pkl", "wb") as f:
                pickle.dump(m, f)
        for dn, m in best_binary_rf.items():
            with open(base_dir / "outputs" / "models" / f"rf_binary_{dn}.pkl", "wb") as f:
                pickle.dump(m, f)
        logger.info("Classification complete for %s.", dataset_name)
