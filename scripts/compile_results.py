"""Compile all results CSVs into a single paper_numbers.json summary."""

from __future__ import annotations

import glob
import json
import logging
import os
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    results_dir = base_dir / "outputs" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fp in glob.glob(str(results_dir / "*.csv")):
        filename = os.path.basename(fp)
        try:
            df = pd.read_csv(fp)
            summary[filename] = df.head().to_dict("list")
        except Exception:
            continue
    with open(results_dir / "paper_numbers.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Results compiled to %s", results_dir / "paper_numbers.json")


if __name__ == "__main__":
    main()
