"""Lag sensitivity study: how does propagation lag affect classification accuracy?"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ocb import build_classification_targets, get_numeric_feature_columns
from ocb.data.loading import prepare_feature_matrices
from ocb.evaluation.diagnostics import activity_breakdown
from ocb.evaluation.metrics import classification_metrics
from ocb.models.train import load_dataset_bundle
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style, save_current_figure

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

LAGGED_BASE_FEATURES = ["Newell_Coupling", "5-M_AE_nT", "SYM/H_INDEX_nT", "BZ__GSM_nT", "FLOW_PRESSURE_nPa"]


def lag_specific_feature_columns(feature_columns, lag_minutes: int):
    lag_columns = [c for c in feature_columns if "_lag_" in c]
    static = [c for c in feature_columns if c not in lag_columns and c not in LAGGED_BASE_FEATURES]
    selected = list(static)
    for base in LAGGED_BASE_FEATURES:
        col = base if lag_minutes == 0 else f"{base}_lag_{lag_minutes}min"
        if col in feature_columns:
            selected.append(col)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Lag sensitivity study.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    apply_publication_style()
    lag_minutes_list = cfg.get("lag_study", {}).get("lag_minutes", [0, 15, 30, 45, 60, 90, 120])

    rows = []
    for dataset_name in ("global_north", "global_south"):
        bundle = load_dataset_bundle(base_dir, dataset_name)
        feature_columns = get_numeric_feature_columns(bundle.full_df)
        train_tgts, _, test_tgts, _ = build_classification_targets(bundle.train_df, bundle.val_df, bundle.test_df)
        y_train, y_test = train_tgts["binary"], test_tgts["binary"]

        for lag in lag_minutes_list:
            lag_feats = lag_specific_feature_columns(feature_columns, lag)
            if len(lag_feats) < 3:
                continue
            prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, lag_feats)
            models = {
                "LogisticRegression": LogisticRegression(max_iter=10000),
                "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=3, random_state=42, n_jobs=-1),
            }
            for mn, model in models.items():
                model.fit(prepared.x_train, y_train)
                preds = model.predict(prepared.x_test)
                probs = model.predict_proba(prepared.x_test)
                metrics = classification_metrics(y_test, preds, probs, average="binary")
                rows.append({
                    "sector": dataset_name, "model": mn, "lag_minutes": lag,
                    "feature_count": len(lag_feats),
                    **{k: v for k, v in metrics.items() if k != "ConfusionMatrix"},
                })

    lag_df = pd.DataFrame(rows)
    out = base_dir / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    lag_df.to_csv(out / "lag_sensitivity.csv", index=False)

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=lag_df, x="lag_minutes", y="BalancedAccuracy", hue="model", style="sector", marker="o")
    plt.title("Lag Sensitivity On The Temporal Test Set")
    plt.xlabel("Propagation lag (minutes)")
    plt.ylabel("Balanced accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_current_figure(base_dir / "outputs" / "figures" / "fig_lag_sensitivity.png")
    plt.close()
    logger.info("Lag sensitivity study complete.")


if __name__ == "__main__":
    main()
