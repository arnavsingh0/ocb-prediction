"""Train models for a single dataset.

Usage:
    python -m scripts.train --dataset dayside_north --task both --gpu
    python -m scripts.train --dataset global_south --task regression --config configs/fast.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ocb import DATASET_NAMES
from ocb.models.train import run_classification_experiments, run_regression_experiments
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _gpu_smoke_test() -> None:
    """Log TensorFlow GPU visibility and XGBoost CUDA availability.

    Helps diagnose silent fallbacks to CPU when a job was meant to be
    GPU-accelerated. Non-fatal; always returns.
    """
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
    try:
        import xgboost as xgb  # type: ignore
        logger.info("XGBoost version: %s; device=cuda will be requested when --gpu is set.", xgb.__version__)
    except Exception as exc:  # noqa: BLE001
        logger.warning("XGBoost smoke test failed: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OCB prediction models for one dataset.")
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_NAMES, help="Dataset to train on.")
    parser.add_argument("--task", type=str, default="both", choices=["regression", "classification", "both"], help="Task type.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to experiment config.")
    parser.add_argument("--gpu", action="store_true", help="Enable GPU acceleration for XGBoost and Keras.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override base output directory.")
    parser.add_argument(
        "--only", type=str, default=None,
        choices=["fast", "neural"],
        help="If set, restrict training to fast (linear/RF/XGB) or neural (MLP/Keras) models.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    if args.output_dir:
        base_dir = Path(args.output_dir)
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    apply_publication_style()

    # GPU smoke test — report whether the requested accelerators are live.
    if args.gpu:
        _gpu_smoke_test()

    # `--only` toggles the training-stage flags. Fast stage runs grid/random searches;
    # neural stage only runs MLPs (sklearn/Keras). This lets SLURM split the work.
    training_cfg = dict(cfg.get("training", {}) or {})
    if args.only == "fast":
        training_cfg["enable_search_models"] = True
        training_cfg["enable_mlp_scikit"] = False
        training_cfg["enable_keras_huber"] = False
    elif args.only == "neural":
        training_cfg["enable_search_models"] = False
        training_cfg["enable_mlp_scikit"] = True
        training_cfg["enable_keras_huber"] = True
    cfg["training"] = training_cfg

    ds = [args.dataset]
    if args.task in ("regression", "both"):
        logger.info("Starting regression experiments for %s (gpu=%s, only=%s)", args.dataset, args.gpu, args.only)
        run_regression_experiments(base_dir=base_dir, dataset_names=ds, use_gpu=args.gpu, config=cfg)
    if args.task in ("classification", "both"):
        logger.info("Starting classification experiments for %s (gpu=%s, only=%s)", args.dataset, args.gpu, args.only)
        run_classification_experiments(base_dir=base_dir, dataset_names=ds, use_gpu=args.gpu, config=cfg)
    logger.info("Training complete for %s.", args.dataset)


if __name__ == "__main__":
    main()
