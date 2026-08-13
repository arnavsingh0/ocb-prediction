"""b2i-prior model: predict current OCB given prior b2i boundary observations.

Fits Ridge / RandomForest / XGBoost under three feature sets per sector:

* ``SW``      — solar wind only (baseline).
* ``AUX``     — only lagged b2i_mag_lat / b2i_mlt.
* ``SW+AUX``  — solar wind augmented with lagged b2i.

Usage:
    python -m scripts.train_b2i_model --dataset nightside_north --gpu
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ocb import DATASET_NAMES
from ocb.models.variants import train_variant
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the b2i-prior model variant.")
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_NAMES)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    apply_publication_style()

    b2i_cfg = cfg.get("b2i_prior", {}) or {}
    lag_minutes = list(b2i_cfg.get("lag_minutes", [5, 15, 30, 60, 120]))
    gap_minutes = int(b2i_cfg.get("gap_minutes", 60))

    train_variant(
        base_dir=base_dir,
        dataset_name=args.dataset,
        variant_label="b2i_prior",
        source_columns=["b2i_mag_lat", "b2i_mlt"],
        output_prefix="b2i_prior",
        lag_minutes=lag_minutes,
        gap_minutes=gap_minutes,
        use_gpu=args.gpu,
        config=cfg,
        rename_aux_as="prev_",
    )
    logger.info("b2i-prior training complete for %s.", args.dataset)


if __name__ == "__main__":
    main()
