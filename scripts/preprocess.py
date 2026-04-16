"""Preprocessing pipeline: load raw data, merge, engineer features, save splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ocb.data.processing import process_all_datasets, save_processed_splits
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess OCB + OMNI data into train/val/test splits.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to experiment config.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config)
    set_global_seeds(cfg["random_seed"])
    apply_publication_style()

    data_cfg = cfg["data_processing"]
    datasets = process_all_datasets(
        base_dir,
        propagation_lag_minutes=data_cfg["propagation_lag_minutes"],
        lag_minutes=data_cfg["lag_minutes"],
        lag_features=data_cfg["lag_features"],
    )
    save_processed_splits(
        datasets,
        base_dir,
        propagation_lag_minutes=data_cfg["propagation_lag_minutes"],
        lag_minutes=data_cfg["lag_minutes"],
    )
    logger.info("Preprocessing complete.")


if __name__ == "__main__":
    main()
