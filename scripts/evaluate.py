"""Post-training evaluation: feature importance, MLT analysis, ablation, calibration plots."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ocb import DATASET_NAMES, build_classification_targets, get_numeric_feature_columns
from ocb.data.loading import build_feature_transformer, prepare_feature_matrices
from ocb.evaluation.importance import compute_mdi_importance, compute_permutation_importance, compute_shap_values
from ocb.models.train import DatasetBundle, load_dataset_bundle
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style, save_current_figure

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run_importance(base_dir: Path) -> None:
    """Phase 3: Feature importance (MDI, permutation, SHAP)."""
    importance_rows = []
    for dataset_name in DATASET_NAMES:
        model_path = base_dir / "outputs" / "models" / f"rf_binary_{dataset_name}.pkl"
        if not model_path.exists():
            logger.warning("No RF binary model for %s, skipping importance.", dataset_name)
            continue
        bundle = load_dataset_bundle(base_dir, dataset_name)
        feature_columns = get_numeric_feature_columns(bundle.full_df)
        prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, feature_columns)
        # SimpleImputer silently drops all-NaN columns (e.g. b5_* on some sectors),
        # so x_test/model.feature_importances_ have fewer columns than the original
        # feature_columns. Align by inspecting statistics_ which is NaN for dropped cols.
        try:
            stats = prepared.transformer.named_steps["imputer"].statistics_
            kept_mask = ~np.isnan(stats)
            feature_columns = [c for c, keep in zip(feature_columns, kept_mask) if keep]
        except Exception:  # noqa: BLE001
            logger.debug("Could not introspect imputer; assuming all features kept.")
        _, _, test_targets, _ = build_classification_targets(bundle.train_df, bundle.val_df, bundle.test_df)
        y_test = test_targets["binary"]
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        mdi = compute_mdi_importance(model, feature_columns)
        perm = compute_permutation_importance(model, prepared.x_test, y_test, feature_columns)
        shap_vals = compute_shap_values(model, prepared.x_test, feature_columns)
        for feat in feature_columns:
            importance_rows.append({
                "sector": dataset_name,
                "feature": feat,
                "mdi": mdi.get(feat, 0.0),
                "perm_mean": perm[feat]["mean"],
                "perm_std": perm[feat]["std"],
                "shap_mean_abs": shap_vals.get(feat, float("nan")) if shap_vals else float("nan"),
            })
    if importance_rows:
        pd.DataFrame(importance_rows).to_csv(base_dir / "outputs" / "results" / "feature_importance.csv", index=False)
    logger.info("Feature importance complete.")


def run_ablation(base_dir: Path) -> None:
    """Phase 6: Feature-set ablation study."""
    rows = []
    for dataset_name in DATASET_NAMES:
        bundle = load_dataset_bundle(base_dir, dataset_name)
        feature_columns = get_numeric_feature_columns(bundle.full_df)
        median_val = float(bundle.train_df["ocb_mlat"].abs().median())
        y_train = (bundle.train_df["ocb_mlat"].abs().to_numpy() >= median_val).astype(int)
        y_test = (bundle.test_df["ocb_mlat"].abs().to_numpy() >= median_val).astype(int)
        coupling_cols = [c for c in feature_columns if "Newell" in c]
        index_cols = [c for c in feature_columns if any(t in c for t in ("AE", "SYM", "AL", "PC"))]
        feature_sets = {
            "A_FULL": feature_columns,
            "B_NO_COUPLING": [c for c in feature_columns if c not in coupling_cols],
            "C_COUPLING_ONLY": [c for c in feature_columns if c in coupling_cols],
            "D_NO_INDICES": [c for c in feature_columns if c not in index_cols],
        }
        for set_name, cols in feature_sets.items():
            if not cols:
                continue
            transformer = build_feature_transformer()
            x_train = transformer.fit_transform(bundle.train_df[cols])
            x_test = transformer.transform(bundle.test_df[cols])
            rf = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=3, n_jobs=-1, random_state=42)
            rf.fit(x_train, y_train)
            preds = rf.predict(x_test)
            probs = rf.predict_proba(x_test)[:, 1]
            rows.append({
                "sector": dataset_name, "feature_set": set_name,
                "accuracy": float(accuracy_score(y_test, preds)),
                "f1": float(f1_score(y_test, preds)),
                "auc": float(roc_auc_score(y_test, probs)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(base_dir / "outputs" / "results" / "ablation_performance.csv", index=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="feature_set", y="accuracy", hue="sector", order=["A_FULL", "B_NO_COUPLING", "C_COUPLING_ONLY", "D_NO_INDICES"])
    plt.title("Feature-set ablation impact on accuracy")
    plt.tight_layout()
    save_current_figure(base_dir / "outputs" / "figures" / "fig_ablation.png")
    plt.close()
    logger.info("Ablation complete.")


def run_calibration_plots(base_dir: Path) -> None:
    """Phase 7: Reliability diagrams."""
    cal_path = base_dir / "outputs" / "results" / "calibration_curves.csv"
    if not cal_path.exists():
        logger.warning("No calibration curves found, skipping.")
        return
    cal_df = pd.read_csv(cal_path)
    sectors = cal_df["sector"].dropna().unique().tolist()
    ncols = 3
    nrows = max(1, (len(sectors) + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5 * nrows))
    axes = np.atleast_1d(axes).flatten()
    for ax, sector in zip(axes, sectors):
        sdf = cal_df[cal_df["sector"] == sector]
        ax.plot([0, 1], [0, 1], linestyle="--", color="black")
        ax.plot(sdf["mean_predicted_probability"], sdf["fraction_of_positives"], marker="o", label=sector)
        ax.set(title=f"Reliability ({sector})", xlabel="Mean predicted prob.", ylabel="Observed positive fraction")
        ax.legend()
    for ax in axes[len(sectors):]:
        ax.axis("off")
    plt.tight_layout()
    save_current_figure(base_dir / "outputs" / "figures" / "fig_reliability_diagrams.png")
    plt.close(fig)
    logger.info("Reliability diagrams complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-training evaluation pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--skip-importance", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-calibration", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    apply_publication_style()

    if not args.skip_importance:
        run_importance(base_dir)
    if not args.skip_ablation:
        run_ablation(base_dir)
    if not args.skip_calibration:
        run_calibration_plots(base_dir)
    logger.info("All evaluation phases complete.")


if __name__ == "__main__":
    main()
