"""Refit only the PIML_ECPC model in colatitude space.

This is a targeted rerun used after the PIML loss was reformulated to
work in magnetic colatitude ``theta = 90 - s*MLat`` rather than signed
MLat (see ``ocb/models/piml.py``). Retraining the full regression +
classification pipeline for six sectors on GPU takes hours; the PIML
MLP itself is small and converges in 5-15 minutes per sector.

Running this script:

    python -m scripts.refit_piml_colatitude --dataset dayside_north --gpu

overwrites:
  * ``outputs/results/ecpc_coefficients_<dataset>.json``
  * ``outputs/results/regression_predictions_<dataset>_PIML_ECPC.csv``
  * the ``PIML_ECPC`` row of
    ``outputs/results/regression_performance_<dataset>.csv``

without touching any other model output. After running across all six
sectors, call ``scripts/compile_results.py`` to rebuild the master
tables and ``scripts/plot_piml_ablation.py`` to regenerate the thesis
coefficient table and ablation figure.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ocb import (
    DATASET_NAMES,
    REGRESSION_TARGET,
    get_numeric_feature_columns,
)
from ocb.data.loading import prepare_feature_matrices
from ocb.evaluation.metrics import regression_metrics
from ocb.models.train import load_dataset_bundle, save_prediction_csv
from ocb.utils.reproducibility import load_config, set_global_seeds

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _gpu_smoke() -> None:
    try:
        import tensorflow as tf  # type: ignore
        gpus = tf.config.list_physical_devices("GPU")
        logger.info("TensorFlow GPU devices visible: %d (%s)", len(gpus), gpus)
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("TensorFlow smoke test failed: %s", exc)


def _update_performance_csv(path: Path, row: dict) -> None:
    """Replace the PIML_ECPC row of a per-sector performance CSV in place."""
    if not path.exists():
        logger.warning("Performance CSV %s missing; writing a new one with only the PIML row.", path)
        pd.DataFrame([row]).to_csv(path, index=False)
        return
    df = pd.read_csv(path)
    mask = df["model"].astype(str) == "PIML_ECPC"
    if mask.any():
        df = df.loc[~mask].copy()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)


def refit_one(base_dir: Path, dataset_name: str, cfg: dict, use_gpu: bool) -> None:
    from ocb.models.piml import ECPCConstrainedMLP, ECPCConstrainedMLPConfig

    logger.info("Refitting PIML_ECPC (colatitude) for %s", dataset_name)
    bundle = load_dataset_bundle(base_dir, dataset_name, config=cfg)
    feature_columns = get_numeric_feature_columns(bundle.full_df)
    prepared = prepare_feature_matrices(bundle.train_df, bundle.val_df, bundle.test_df, feature_columns)
    y_train = bundle.train_df[REGRESSION_TARGET].to_numpy()
    y_val = bundle.val_df[REGRESSION_TARGET].to_numpy()
    y_test = bundle.test_df[REGRESSION_TARGET].to_numpy()

    train_cfg = (cfg.get("training", {}) or {})
    piml_cfg = ECPCConstrainedMLPConfig(
        feature_columns=list(feature_columns),
        hidden_sizes=tuple(train_cfg.get("piml_hidden", [128, 64, 32])),
        lambda_physics=float(train_cfg.get("piml_lambda", 1e-3)),
        batch_size=int(train_cfg.get("keras_huber_batch_size", 1024)),
        epochs=int(train_cfg.get("piml_epochs", 60)),
        learning_rate=float(train_cfg.get("piml_lr", 1e-3)),
        target_coordinate="colatitude",
    )
    piml = ECPCConstrainedMLP(piml_cfg)
    piml.fit(prepared.x_train, y_train, prepared.x_val, y_val)
    preds = piml.predict(prepared.x_test)

    # Climatology target (mean of raw training target) for skill score.
    clim = np.full(len(y_test), y_train.mean())
    metrics = regression_metrics(y_test, preds, climatology_prediction=clim)

    coeffs = piml.ecpc_coefficients_
    logger.info(
        "  alpha=%.4f  beta=%.4f  sign=%+d  coord=%s  RMSE=%.4f",
        coeffs["alpha"], coeffs["beta"], coeffs["hemisphere_sign"],
        coeffs["target_coordinate"], metrics["RMSE"],
    )

    # Persist: predictions CSV, ECPC coefficients JSON, updated performance CSV,
    # and Keras weights.
    results_dir = base_dir / "outputs" / "results"
    models_dir = base_dir / "outputs" / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    save_prediction_csv(
        results_dir / f"regression_predictions_{dataset_name}_PIML_ECPC.csv",
        bundle.test_df["datetime"], y_test, preds,
    )
    with open(results_dir / f"ecpc_coefficients_{dataset_name}.json", "w") as f:
        json.dump({
            "sector": dataset_name,
            "lambda_physics": piml_cfg.lambda_physics,
            **coeffs,
            "history": piml.history_,
        }, f, indent=2, default=str)
    try:
        piml.model_.save(models_dir / f"piml_ecpc_{dataset_name}.keras")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Skipping Keras weight save: %s", exc)

    row = {
        "model": "PIML_ECPC",
        "sector": dataset_name,
        **metrics,
        "best_params": (
            f"lambda={piml_cfg.lambda_physics}, "
            f"alpha={coeffs['alpha']:.3g}, beta={coeffs['beta']:.3g}, "
            f"sign={coeffs['hemisphere_sign']:+d}, coord={coeffs['target_coordinate']}"
        ),
    }
    _update_performance_csv(
        results_dir / f"regression_performance_{dataset_name}.csv",
        row,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Refit PIML_ECPC in colatitude space for one sector.")
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_NAMES)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--gpu", action="store_true", help="Run the smoke test and rely on TF autoplacement on the GPU.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))

    if args.gpu:
        _gpu_smoke()

    refit_one(base_dir, args.dataset, cfg, use_gpu=args.gpu)
    logger.info("Done.")


if __name__ == "__main__":
    main()
