"""Autoregressive OCB model: predict current OCB from past OCB values.

Fits Ridge / RandomForest / XGBoost under three feature sets per sector:

* ``SW``      — solar-wind + indices (baseline).
* ``AUX``     — only lagged OCB values (prev_ocb_mlat_lag_{L}min).
* ``SW+AUX``  — solar wind augmented with lagged OCB.

Writes sharded outputs so parallel SLURM array tasks don't race.

Usage:
    python -m scripts.train_ar_ocb --dataset global_north --gpu
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ocb import DATASET_NAMES, REGRESSION_TARGET
from ocb.models.variants import train_variant
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AR-OCB model variant.")
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_NAMES)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    apply_publication_style()

    ar_cfg = cfg.get("ar_ocb", {}) or {}
    lag_minutes = list(ar_cfg.get("lag_minutes", [5, 15, 30, 60, 120]))
    gap_minutes = int(ar_cfg.get("gap_minutes", 60))

    train_variant(
        base_dir=base_dir,
        dataset_name=args.dataset,
        variant_label="ar_ocb",
        source_columns=[REGRESSION_TARGET],
        output_prefix="ar_ocb",
        lag_minutes=lag_minutes,
        gap_minutes=gap_minutes,
        use_gpu=args.gpu,
        config=cfg,
        rename_aux_as="prev_",
    )
    logger.info("AR-OCB training complete for %s.", args.dataset)


if __name__ == "__main__":
    main()
