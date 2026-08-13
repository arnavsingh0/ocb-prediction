"""Merge per-dataset result shards into canonical aggregate tables.

Parallel SLURM array tasks each write ``{base}_{dataset}.csv`` (and
``{base}_{dataset}.json`` for hyperparameters). This script concatenates them
into the canonical ``{base}.csv`` / ``.json`` that the rest of the paper
pipeline expects, then produces a small ``paper_numbers.json`` summary.

Safe to run multiple times — missing shards are skipped with warnings.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

from ocb import DATASET_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shard merging
# ---------------------------------------------------------------------------


#: Each tuple is (canonical_output_filename, shard_prefix). A shard is called
#: ``{shard_prefix}_{dataset}.csv`` (dataset is one of ``DATASET_NAMES``).
CSV_SHARDS: List[tuple[str, str]] = [
    ("regression_performance_table.csv", "regression_performance"),
    ("regression_activity_breakdown.csv", "regression_activity_breakdown"),
    ("bootstrap_ci_regression.csv", "bootstrap_ci_regression"),
    ("classification_performance_table.csv", "classification_performance"),
    ("classification_activity_breakdown.csv", "classification_activity_breakdown"),
    ("calibration_curves.csv", "calibration_curves"),
    ("roc_curves.csv", "roc_curves"),
    ("pr_curves.csv", "pr_curves"),
    ("bootstrap_ci_classification.csv", "bootstrap_ci_classification"),
    ("ar_ocb_performance.csv", "ar_ocb_performance"),
    ("b2i_prior_performance.csv", "b2i_prior_performance"),
    ("ar_ocb_overfit_diagnostics.csv", "ar_ocb_overfit_diagnostics"),
    ("b2i_prior_overfit_diagnostics.csv", "b2i_prior_overfit_diagnostics"),
    ("overfit_diagnostics_regression.csv", "overfit_diagnostics_regression"),
    ("quantile_performance.csv", "quantile_performance"),
    ("quantile_overfit_diagnostics.csv", "quantile_overfit_diagnostics"),
    ("polar_approach_comparison.csv", "polar_approach_comparison"),
    ("binary_thresholds.csv", "binary_thresholds"),
    ("calibration_selection.csv", "calibration_selection"),
    ("threshold_tuning.csv", "threshold_tuning"),
]


#: Canonical (non-shard) CSVs that the thesis, scripts, or the evaluate
#: pipeline expects to exist after ``compile_results`` + ``evaluate`` +
#: variant training have completed. This is consulted purely for a
#: diagnostic report (``csv_manifest_report.json``); nothing is deleted.
CSV_MANIFEST: List[str] = [
    # Headline tables cited in the thesis:
    "regression_performance_table.csv",
    "classification_performance_table.csv",
    "quantile_performance.csv",
    "variant_bonus_summary.csv",
    "bootstrap_ci_regression.csv",
    "bootstrap_ci_classification.csv",
    "overfit_diagnostics_regression.csv",
    "feature_importance.csv",
    "polar_approach_comparison.csv",
    "calibration_selection.csv",
    "split_timestamps.csv",
    "binary_thresholds.csv",
    "threshold_tuning.csv",
    "calibration_curves.csv",
    "roc_curves.csv",
    "pr_curves.csv",
    "ar_ocb_performance.csv",
    "b2i_prior_performance.csv",
    "ar_ocb_overfit_diagnostics.csv",
    "b2i_prior_overfit_diagnostics.csv",
    "quantile_overfit_diagnostics.csv",
    "regression_activity_breakdown.csv",
    "classification_activity_breakdown.csv",
]


JSON_SHARDS: List[tuple[str, str, str]] = [
    # (canonical, shard_prefix, config_vs_results) — config goes under configs/, results under outputs/results/
    ("best_regression_hyperparameters.json", "best_regression_hyperparameters", "configs"),
    ("best_classification_hyperparameters.json", "best_classification_hyperparameters", "configs"),
    ("bin_thresholds.json", "bin_thresholds", "outputs/results"),
]


def _merge_csv_shards(base_dir: Path, canonical: str, prefix: str) -> None:
    results_dir = base_dir / "outputs" / "results"
    pattern = str(results_dir / f"{prefix}_*.csv")
    shards = sorted(glob.glob(pattern))
    # The canonical merged file lives in the same directory and also matches
    # ``{prefix}_*.csv`` (for example ``regression_performance_table.csv``),
    # so exclude it to avoid fold-in-on-itself duplication on re-runs.
    shards = [s for s in shards if os.path.basename(s) != canonical]
    if not shards:
        logger.warning("No shards found for %s (pattern=%s).", canonical, pattern)
        return
    frames = []
    for shard in shards:
        try:
            frames.append(pd.read_csv(shard))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping unreadable shard %s: %s", shard, exc)
    if not frames:
        return
    merged = pd.concat(frames, ignore_index=True)
    # Dedupe on the full row to handle re-runs.
    merged = merged.drop_duplicates(ignore_index=True)
    out = results_dir / canonical
    merged.to_csv(out, index=False)
    logger.info("Wrote %s from %d shards (%d rows).", out, len(frames), len(merged))


def _merge_json_shards(base_dir: Path, canonical: str, prefix: str, where: str) -> None:
    results_dir = base_dir / "outputs" / "results"
    configs_dir = base_dir / "configs"
    # Shards always live in results or configs, depending on the source.
    if where == "configs":
        shard_dir = configs_dir
        out_path = configs_dir / canonical
    else:
        shard_dir = results_dir
        out_path = results_dir / canonical
    pattern = str(shard_dir / f"{prefix}_*.json")
    shards = sorted(glob.glob(pattern))
    # Skip the already-merged canonical file.
    shards = [s for s in shards if os.path.basename(s) != canonical]
    if not shards:
        logger.warning("No JSON shards found for %s (pattern=%s).", canonical, pattern)
        return
    merged: Dict[str, object] = {}
    for shard in shards:
        try:
            with open(shard) as f:
                payload = json.load(f)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping unreadable JSON shard %s: %s", shard, exc)
            continue
        if isinstance(payload, dict):
            merged.update(payload)
        else:
            logger.warning("Unexpected JSON payload in %s (expected dict), skipping.", shard)
    if not merged:
        return
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2, default=str)
    logger.info("Wrote %s from %d JSON shards.", out_path, len(shards))


# ---------------------------------------------------------------------------
# paper_numbers.json summary
# ---------------------------------------------------------------------------


def _write_paper_numbers(base_dir: Path) -> None:
    results_dir = base_dir / "outputs" / "results"
    summary: Dict[str, Dict[str, object]] = {}
    for fp in glob.glob(str(results_dir / "*.csv")):
        name = os.path.basename(fp)
        # Skip per-dataset shards — they're already merged into canonical files.
        shard_pattern = re.compile(r"_(" + "|".join(DATASET_NAMES) + r")\.csv$")
        if shard_pattern.search(name):
            continue
        try:
            df = pd.read_csv(fp)
            summary[name] = {
                "rows": int(len(df)),
                "columns": list(df.columns)[:40],
                "head": df.head().to_dict("list"),
            }
        except Exception:  # noqa: BLE001
            continue
    with open(results_dir / "paper_numbers.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("paper_numbers.json written with %d entries.", len(summary))


def main() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    (base_dir / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    (base_dir / "configs").mkdir(parents=True, exist_ok=True)

    for canonical, prefix in CSV_SHARDS:
        _merge_csv_shards(base_dir, canonical, prefix)
    for canonical, prefix, where in JSON_SHARDS:
        _merge_json_shards(base_dir, canonical, prefix, where)

    _write_paper_numbers(base_dir)
    _write_csv_manifest_report(base_dir)


def _write_csv_manifest_report(base_dir: Path) -> None:
    results_dir = base_dir / "outputs" / "results"
    present = {os.path.basename(p) for p in glob.glob(str(results_dir / "*.csv"))}
    missing = sorted(set(CSV_MANIFEST) - present)
    for name in missing:
        logger.warning("CSV_MANIFEST: expected %s missing from outputs/results/.", name)
    report = {
        "expected": sorted(CSV_MANIFEST),
        "present": sorted(present & set(CSV_MANIFEST)),
        "missing": missing,
    }
    with open(results_dir / "csv_manifest_report.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
