"""Preprocessing pipeline: load raw data, merge, engineer features, save splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ocb.data.processing import PreprocessingStats, process_all_datasets, save_processed_splits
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
    pre_cfg = cfg.get("preprocessing", {}) or {}
    stats = PreprocessingStats()
    datasets = process_all_datasets(
        base_dir,
        propagation_lag_minutes=data_cfg["propagation_lag_minutes"],
        lag_minutes=data_cfg["lag_minutes"],
        lag_features=data_cfg["lag_features"],
        min_abs_mlat=float(pre_cfg.get("min_abs_mlat", 40.0)),
        max_abs_mlat=float(pre_cfg.get("max_abs_mlat", 90.0)),
        stats=stats,
    )
    save_processed_splits(
        datasets,
        base_dir,
        propagation_lag_minutes=data_cfg["propagation_lag_minutes"],
        lag_minutes=data_cfg["lag_minutes"],
        stats=stats,
    )
    _ensure_preprocessing_stats_mirror(base_dir, stats)
    logger.info("Preprocessing complete. Stats written to data/processed/preprocessing_stats.{json,md}")


def _ensure_preprocessing_stats_mirror(base_dir: Path, stats: PreprocessingStats) -> None:
    """Mirror the funnel stats into ``outputs/results/`` for the thesis bundle.

    ``save_processed_splits`` only writes to ``data/processed/`` since it owns
    the CSV split artifacts. We copy the same content into ``outputs/results``
    so the results directory is self-contained — this was missing in the last
    run which made the preprocessing funnel figure look orphaned.
    """
    import json

    src_dir = base_dir / "data" / "processed"
    dst_dir = base_dir / "outputs" / "results"
    dst_dir.mkdir(parents=True, exist_ok=True)

    payload = stats.to_dict() if stats is not None else None
    if payload is None:
        return
    with open(dst_dir / "preprocessing_stats.json", "w") as f:
        json.dump(payload, f, indent=2)
    with open(dst_dir / "preprocessing_stats.md", "w") as f:
        f.write(stats.to_markdown())
    logger.info("Mirrored preprocessing stats to %s", dst_dir)


if __name__ == "__main__":
    main()
