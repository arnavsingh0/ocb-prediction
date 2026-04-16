"""Training loop, hyperparameter search, and model persistence."""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
from ocb.data.splits import apply_temporal_split, build_blocked_time_series_folds, default_temporal_split_config
from ocb.evaluation.calibration import binary_calibration_frame, binary_curve_frames, calibrate_classifier
from ocb.evaluation.diagnostics import activity_breakdown, bootstrap_metric_ci, residual_frame
from ocb.evaluation.metrics import classification_metrics, regression_metrics
from ocb.models.registry import classification_model_specs, regression_model_specs
from ocb.visualization.figures import apply_publication_style, plot_confusion_matrix, plot_regression_diagnostics, save_current_figure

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


def load_dataset_bundle(base_dir: Path, dataset_name: str) -> DatasetBundle:
    full_df = load_combined_processed_dataset(base_dir, dataset_name)
    split_indices = apply_temporal_split(full_df, default_temporal_split_config())
    train_df = full_df.iloc[split_indices["train_idx"]].reset_index(drop=True)
    val_df = full_df.iloc[split_indices["val_idx"]].reset_index(drop=True)
    test_df = full_df.iloc[split_indices["test_idx"]].reset_index(drop=True)
    cv_folds = build_blocked_time_series_folds(
        train_df,
        train_idx=np.arange(len(train_df)),
        gap_hours=default_temporal_split_config().gap_hours,
        n_splits=default_temporal_split_config().cv_splits,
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


def run_search(estimator, param_grid, search_kind: str, cv, scoring: str, x_train: np.ndarray, y_train: np.ndarray):
    if search_kind == "random":
        search = RandomizedSearchCV(
            estimator, param_grid, n_iter=min(4, max(1, len(param_grid))),
            cv=cv, scoring=scoring, n_jobs=1, random_state=42,
        )
    else:
        search = GridSearchCV(estimator, param_grid, cv=cv, scoring=scoring, n_jobs=-1)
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
    pd.DataFrame({"datetime": pd.to_datetime(datetimes, format="mixed"), "actual": actual, "predicted": predicted}).to_csv(
        path, index=False
    )


def maybe_train_keras_huber(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    use_gpu: bool = False,
) -> Optional[Tuple[str, object, np.ndarray]]:
    if Sequential is None or Dense is None or Huber is None or EarlyStopping is None:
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
        epochs=100, batch_size=1024,
        callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
        verbose=0,
    )
    predictions = model.predict(x_val, verbose=0).flatten()
    return ("MLP_Huber", model, predictions)


def run_regression_experiments(
    base_dir: Path,
    dataset_names: Sequence[str] = DATASET_NAMES,
    use_gpu: bool = False,
) -> None:
    ensure_output_dirs(base_dir)
    all_results: List[Dict] = []
    activity_rows: List[pd.DataFrame] = []
    bootstrap_rows: List[Dict] = []
    hp_registry: Dict = {}

    for dataset_name in dataset_names:
        logger.info("Regression: %s", dataset_name)
        bundle = load_dataset_bundle(base_dir, dataset_name)
        feature_columns = get_numeric_feature_columns(bundle.full_df)
        prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, feature_columns)
        y_train = bundle.train_df[REGRESSION_TARGET].to_numpy()
        y_val = bundle.val_df[REGRESSION_TARGET].to_numpy()
        y_test = bundle.test_df[REGRESSION_TARGET].to_numpy()
        clim_pred = np.full(len(y_test), y_train.mean())
        hp_registry[dataset_name] = {}

        baselines = []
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
            for metric_name, fn in [
                ("RMSE", lambda yt, yp: np.sqrt(mean_squared_error(yt, yp))),
                ("MAE", lambda yt, yp: np.mean(np.abs(yt - yp))),
            ]:
                ci = bootstrap_metric_ci(y_test, preds, fn)
                bootstrap_rows.append({"task": "regression", "model": mn, "sector": dataset_name, "metric": metric_name, **ci})
            if mn == "Persistence":
                pred_df = residual_frame(bundle.test_df["datetime"], y_test, preds)
                plot_regression_diagnostics(
                    base_dir / "outputs" / "figures" / f"fig05_residual_{dataset_name}.png",
                    pred_df, f"Residuals ({dataset_name})",
                )

        for mn, estimator, grid, sk in regression_model_specs(use_gpu=use_gpu):
            search = run_search(estimator, grid, sk, bundle.cv_folds, "neg_root_mean_squared_error", prepared.x_train, y_train)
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
            all_results.append({"model": mn, "sector": dataset_name, **metrics, "best_params": json.dumps(search.best_params_)})
            act = activity_breakdown(bundle.test_df, y_test, preds, task="regression")
            if not act.empty:
                act["model"], act["sector"] = mn, dataset_name
                activity_rows.append(act)

        mlp = MLPRegressor(hidden_layer_sizes=(256, 128, 64), activation="relu", solver="adam", max_iter=2000, random_state=42)
        mlp.fit(prepared.x_train, y_train)
        mlp_preds = mlp.predict(prepared.x_test)
        with open(base_dir / "outputs" / "models" / f"mlp_scikit_reg_{dataset_name}.pkl", "wb") as f:
            pickle.dump(mlp, f)
        save_prediction_csv(
            base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_MLP_scikit.csv",
            bundle.test_df["datetime"], y_test, mlp_preds,
        )
        all_results.append({"model": "MLP_scikit", "sector": dataset_name, **regression_metrics(y_test, mlp_preds, climatology_prediction=clim_pred), "best_params": "fixed"})

        keras_result = maybe_train_keras_huber(prepared.x_train, y_train, prepared.x_val, y_val, use_gpu=use_gpu)
        if keras_result is not None:
            mn, keras_model, _ = keras_result
            test_preds = keras_model.predict(prepared.x_test, verbose=0).flatten()
            keras_model.save(base_dir / "outputs" / "models" / f"mlp_huber_reg_{dataset_name}.keras")
            save_prediction_csv(
                base_dir / "outputs" / "results" / f"regression_predictions_{dataset_name}_{mn}.csv",
                bundle.test_df["datetime"], y_test, test_preds,
            )
            all_results.append({"model": mn, "sector": dataset_name, **regression_metrics(y_test, test_preds, climatology_prediction=clim_pred), "best_params": "fixed"})

    out = base_dir / "outputs" / "results"
    pd.DataFrame(all_results).to_csv(out / "regression_performance_table.csv", index=False)
    if activity_rows:
        pd.concat(activity_rows, ignore_index=True).to_csv(out / "regression_activity_breakdown.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(out / "bootstrap_ci_regression.csv", index=False)
    with open(base_dir / "configs" / "best_regression_hyperparameters.json", "w") as f:
        json.dump(hp_registry, f, indent=2)
    logger.info("Regression experiments complete.")


def run_classification_experiments(
    base_dir: Path,
    dataset_names: Sequence[str] = DATASET_NAMES,
    use_gpu: bool = False,
) -> None:
    ensure_output_dirs(base_dir)
    all_results: List[Dict] = []
    activity_rows: List[pd.DataFrame] = []
    bootstrap_rows: List[Dict] = []
    thresholds_reg: Dict = {}
    hp_registry: Dict = {}
    cal_rows: List[pd.DataFrame] = []
    roc_rows: List[pd.DataFrame] = []
    pr_rows: List[pd.DataFrame] = []
    best_binary: Dict = {}
    best_binary_rf: Dict = {}

    for dataset_name in dataset_names:
        logger.info("Classification: %s", dataset_name)
        bundle = load_dataset_bundle(base_dir, dataset_name)
        feature_columns = get_numeric_feature_columns(bundle.full_df)
        prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, feature_columns)
        train_tgts, val_tgts, test_tgts, thresholds = build_classification_targets(bundle.train_df, bundle.val_df, bundle.test_df)
        thresholds_reg[dataset_name] = thresholds
        hp_registry[dataset_name] = {}
        best_score = -np.inf
        best_model = None

        for tgt_name in ("binary", "4-bin", "10-bin"):
            y_train, y_val, y_test = train_tgts[tgt_name], val_tgts[tgt_name], test_tgts[tgt_name]
            avg = "binary" if tgt_name == "binary" else "macro"
            majority = np.bincount(y_train).argmax()
            persist_pred = persistence_class_predictions(y_train, y_test)
            majority_pred = np.full_like(y_test, majority)

            for mn, preds in [("Persistence", persist_pred), ("Climatology", majority_pred)]:
                metrics = classification_metrics(y_test, preds, average=avg)
                all_results.append({"model": mn, "sector": dataset_name, "target": tgt_name, **metrics, "best_params": "baseline"})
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

            for mn, estimator, grid, sk in classification_model_specs(use_gpu=use_gpu):
                search = run_search(estimator, grid, sk, bundle.cv_folds, "balanced_accuracy", prepared.x_train, y_train)
                best = search.best_estimator_
                hp_registry[dataset_name].setdefault(tgt_name, {})[mn] = search.best_params_
                probs = safe_predict_proba(best, prepared.x_test)
                preds = best.predict(prepared.x_test)
                metrics = classification_metrics(y_test, preds, probs, average=avg)
                all_results.append({"model": mn, "sector": dataset_name, "target": tgt_name, **metrics, "best_params": json.dumps(search.best_params_)})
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
                cal = calibrate_classifier(best_model, prepared.x_train, y_train, cv=bundle.cv_folds, method="sigmoid")
                cal_probs = safe_predict_proba(cal, prepared.x_test)
                cal_preds = cal.predict(prepared.x_test)
                cal_metrics = classification_metrics(y_test, cal_preds, cal_probs, average="binary")
                all_results.append({"model": "CalibratedBinary", "sector": dataset_name, "target": tgt_name, **cal_metrics, "best_params": "sigmoid"})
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
                plot_confusion_matrix(
                    base_dir / "outputs" / "figures" / f"fig06_confusion_{dataset_name}.png",
                    cm, f"Binary confusion ({dataset_name})",
                )

    out = base_dir / "outputs" / "results"
    pd.DataFrame(all_results).to_csv(out / "classification_performance_table.csv", index=False)
    if activity_rows:
        pd.concat(activity_rows, ignore_index=True).to_csv(out / "classification_activity_breakdown.csv", index=False)
    if cal_rows:
        pd.concat(cal_rows, ignore_index=True).to_csv(out / "calibration_curves.csv", index=False)
    if roc_rows:
        pd.concat(roc_rows, ignore_index=True).to_csv(out / "roc_curves.csv", index=False)
    if pr_rows:
        pd.concat(pr_rows, ignore_index=True).to_csv(out / "pr_curves.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(out / "bootstrap_ci_classification.csv", index=False)
    with open(out / "bin_thresholds.json", "w") as f:
        json.dump(thresholds_reg, f, indent=2)
    with open(base_dir / "configs" / "best_classification_hyperparameters.json", "w") as f:
        json.dump(hp_registry, f, indent=2)
    for dn, m in best_binary.items():
        with open(base_dir / "outputs" / "models" / f"best_binary_{dn}.pkl", "wb") as f:
            pickle.dump(m, f)
    for dn, m in best_binary_rf.items():
        with open(base_dir / "outputs" / "models" / f"rf_binary_{dn}.pkl", "wb") as f:
            pickle.dump(m, f)
    logger.info("Classification experiments complete.")
