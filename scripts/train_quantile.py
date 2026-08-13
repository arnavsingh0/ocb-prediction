"""Train per-sector quantile regression models for OCB MLat.

Saves a ``QuantileBundle`` per sector and writes p10/p50/p90 predictions
for each test row.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ocb import DATASET_NAMES, REGRESSION_TARGET, get_numeric_feature_columns
from ocb.data.loading import prepare_feature_matrices
from ocb.evaluation.metrics import regression_metrics
from ocb.evaluation.overfitting import overfit_table
from ocb.models.conformal import split_conformal_quantiles
from ocb.models.quantile import DEFAULT_QUANTILES, quantile_pinball_loss, train_quantile_regressor
from ocb.models.train import load_dataset_bundle
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the quantile-regression OCB model.")
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_NAMES)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    apply_publication_style()

    bundle = load_dataset_bundle(base_dir, args.dataset, config=cfg)
    if bundle.full_df.empty:
        logger.warning("Empty bundle for %s; skipping.", args.dataset)
        return

    feature_columns = get_numeric_feature_columns(bundle.full_df)
    prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, feature_columns)
    y_train = bundle.train_df[REGRESSION_TARGET].to_numpy()
    y_val = bundle.val_df[REGRESSION_TARGET].to_numpy()
    y_test = bundle.test_df[REGRESSION_TARGET].to_numpy()
    if len(y_test) == 0:
        logger.warning("%s: no test rows.", args.dataset)
        return

    quantiles = list((cfg.get("quantile", {}) or {}).get("quantiles", DEFAULT_QUANTILES))
    bundle_q = train_quantile_regressor(
        prepared.x_train, y_train, quantiles=quantiles,
        use_gpu=args.gpu, config=cfg,
        feature_columns=feature_columns,
        dataset_name=args.dataset,
    )

    train_pred = bundle_q.predict(prepared.x_train)
    val_pred = bundle_q.predict(prepared.x_val)
    test_pred = bundle_q.predict(prepared.x_test)

    p50_idx = int(np.argmin(np.abs(np.array(quantiles) - 0.5)))
    median_test_preds = test_pred[:, p50_idx]
    median_train_preds = train_pred[:, p50_idx]
    median_val_preds = val_pred[:, p50_idx]

    clim_pred = np.full(len(y_test), float(np.mean(y_train)))
    metrics = regression_metrics(y_test, median_test_preds, climatology_prediction=clim_pred)
    pinball = quantile_pinball_loss(y_test, test_pred, quantiles)

    # Split-conformal calibration (Phase E). We use the widest central band
    # available in the quantile set (min vs max quantile) to inflate the
    # intervals so val coverage matches nominal 1 - (min + (1-max)) level.
    lo_q_idx = int(np.argmin(quantiles))
    hi_q_idx = int(np.argmax(quantiles))
    alpha = float(min(quantiles)) + (1.0 - float(max(quantiles)))
    conformal = split_conformal_quantiles(
        val_pred[:, lo_q_idx], val_pred[:, hi_q_idx], y_val, alpha=alpha,
    )
    eps = conformal.epsilon
    cal_test_lo = test_pred[:, lo_q_idx] - eps
    cal_test_hi = test_pred[:, hi_q_idx] + eps
    empirical_cover_raw = float(np.mean(
        (y_test >= test_pred[:, lo_q_idx]) & (y_test <= test_pred[:, hi_q_idx])
    ))
    empirical_cover_cal = float(np.mean((y_test >= cal_test_lo) & (y_test <= cal_test_hi)))
    pinball["conformal_epsilon"] = eps
    pinball["coverage_raw_test"] = empirical_cover_raw
    pinball["coverage_cal_test"] = empirical_cover_cal
    pinball["coverage_nominal"] = 1.0 - alpha
    # Flag physics-informed modifications so the thesis table can split
    # monotone-constrained vs. vanilla quantile runs unambiguously.
    pinball["monotone_constraints_applied"] = bool(
        (cfg.get("xgboost", {}) or {}).get("monotone_constraints")
    )
    pinball["noncrossing_enforced"] = True  # QuantileBundle.predict sorts rows

    out_results_dir = base_dir / "outputs" / "results"
    out_models_dir = base_dir / "outputs" / "models"
    out_results_dir.mkdir(parents=True, exist_ok=True)
    out_models_dir.mkdir(parents=True, exist_ok=True)

    with open(out_models_dir / f"quantile_{args.dataset}.pkl", "wb") as f:
        pickle.dump({
            "bundle": bundle_q,
            "feature_columns": feature_columns,
            "transformer": prepared.transformer,
        }, f)

    pred_df = pd.DataFrame({
        "datetime": bundle.test_df["datetime"].to_numpy(),
        "actual": y_test,
    })
    for j, q in enumerate(quantiles):
        pred_df[f"p{int(q * 100):02d}"] = test_pred[:, j]
    pred_df["predicted"] = median_test_preds
    # Conformal-calibrated interval columns — consumers can plot these
    # alongside the raw quantiles to verify the calibration did its job.
    pred_df[f"p{int(min(quantiles) * 100):02d}_cal"] = cal_test_lo
    pred_df[f"p{int(max(quantiles) * 100):02d}_cal"] = cal_test_hi
    pred_df.to_csv(out_results_dir / f"quantile_predictions_{args.dataset}.csv", index=False)

    perf_row = {
        "sector": args.dataset,
        "model": "Quantile",
        "feature_count": len(feature_columns),
        **metrics,
        **pinball,
    }
    pd.DataFrame([perf_row]).to_csv(
        out_results_dir / f"quantile_performance_{args.dataset}.csv",
        index=False,
    )

    of_train_test = overfit_table(
        type("MedianShim", (), {"predict": staticmethod(lambda x: bundle_q.predict(x)[:, p50_idx])}),
        prepared.x_train, y_train, prepared.x_val, y_val, prepared.x_test, y_test,
    )
    pd.DataFrame([{"sector": args.dataset, "model": "Quantile", **of_train_test}]).to_csv(
        out_results_dir / f"quantile_overfit_diagnostics_{args.dataset}.csv",
        index=False,
    )

    summary = {
        "sector": args.dataset,
        "quantiles": quantiles,
        "metrics": {**metrics, **pinball},
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
    }
    with open(out_results_dir / f"quantile_summary_{args.dataset}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(
        "Quantile training complete for %s: RMSE=%.3f deg, coverage raw=%.3f, "
        "calibrated=%.3f (nominal %.2f), epsilon=%.3f deg",
        args.dataset, metrics["RMSE"], empirical_cover_raw,
        empirical_cover_cal, 1.0 - alpha, eps,
    )


if __name__ == "__main__":
    main()
