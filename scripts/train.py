"""Train models for a single dataset.

Usage:
    python -m scripts.train --dataset dayside_north --task both --gpu
    python -m scripts.train --dataset global_south --task regression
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OCB prediction models for one dataset.")
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_NAMES, help="Dataset to train on.")
    parser.add_argument("--task", type=str, default="both", choices=["regression", "classification", "both"], help="Task type.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to experiment config.")
    parser.add_argument("--gpu", action="store_true", help="Enable GPU acceleration for XGBoost and Keras.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override base output directory.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    if args.output_dir:
        base_dir = Path(args.output_dir)
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    apply_publication_style()

    ds = [args.dataset]
    if args.task in ("regression", "both"):
        logger.info("Starting regression experiments for %s (gpu=%s)", args.dataset, args.gpu)
        run_regression_experiments(base_dir=base_dir, dataset_names=ds, use_gpu=args.gpu)
    if args.task in ("classification", "both"):
        logger.info("Starting classification experiments for %s (gpu=%s)", args.dataset, args.gpu)
        run_classification_experiments(base_dir=base_dir, dataset_names=ds, use_gpu=args.gpu)
    logger.info("Training complete for %s.", args.dataset)


if __name__ == "__main__":
    main()
