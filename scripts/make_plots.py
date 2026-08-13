"""Generate thesis figures.

Recreates the three figures supplied with the thesis — MLT histogram,
feature correlation matrix, polar MLT x MLat density — plus physics-oriented
storm-condition overlays for each sector's best regression model.

Usage:
    python -m scripts.make_plots --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from ocb import DATASET_NAMES
from ocb.data.loading import load_combined_processed_dataset
from ocb.utils.reproducibility import load_config, set_global_seeds
from ocb.visualization.figures import apply_publication_style
from ocb.visualization.polar_ocb import (
    render_all_geographic_plots,
    render_all_polar_plots,
)
from ocb.visualization.variant_bonus import (
    compute_storm_bonus,
    plot_variant_bonus_waterfall,
)
from ocb.visualization.thesis_plots import (
    DEFAULT_CORRELATION_FEATURES,
    default_storm_buckets,
    plot_bz_southward_event_panel,
    plot_classification_binning_comparison,
    plot_feature_correlation_matrix,
    plot_mlt_histogram,
    plot_overfit_gap_bar,
    plot_polar_mlt_maglat_density,
    plot_preprocessing_funnel,
    plot_regression_diagnostics_panel,
    plot_residual_vs_newell_coupling,
    plot_storm_condition_overlay,
    plot_storm_mix_by_split,
    plot_storm_scatter_hexbin,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


PREDICTION_FILE_RE = re.compile(r"regression_predictions_(?P<sector>[a-z_]+)_(?P<model>[A-Za-z0-9_]+)\.csv")


SECTORS: Tuple[str, ...] = (
    "dayside_north",
    "dayside_south",
    "nightside_north",
    "nightside_south",
    "global_north",
    "global_south",
)

#: Canonical thesis-figure set. Every file in this manifest should be produced
#: by a single invocation of ``scripts.make_plots`` (after results have been
#: compiled) and should also be referenced from ``thesis.tex`` or the audit
#: document. ``.pdf`` siblings are expected to accompany every ``.png`` entry.
FIGURE_MANIFEST: Tuple[str, ...] = (
    "fig_mlt_histogram.png",
    "fig_feature_correlation_matrix.png",
    "fig_polar_mlt_maglat_density.png",
    "fig_bz_storm_event.png",
    "fig_preprocessing_funnel.png",
    "fig_storm_mix_by_split.png",
    "fig_overfit_gap.png",
    "fig_variant_bonus_waterfall.png",
    "fig_classification_binning_comparison.png",
    "fig_sector_rmse_bar.png",
    "fig_feature_importance_panel.png",
    *(f"fig_storm_overlay_{s}.png" for s in SECTORS),
    *(f"fig_storm_hexbin_{s}.png" for s in SECTORS),
    *(f"fig_residual_vs_newell_{s}.png" for s in SECTORS),
    *(f"fig_feature_importance_{s}.png" for s in SECTORS),
    *(f"polar_ocb_continuous_{h}_{b}.png"
      for h in ("north", "south")
      for b in ("quiet", "moderate", "strong")),
    *(f"polar_ocb_geographic_{h}_{kind}.png"
      for h in ("north", "south")
      for kind in ("global", "stitched")),
    *(f"polar_ocb_severity_grid_{h}.png" for h in ("north", "south")),
    # PIML diagnostics (optional; skipped if PIML artefacts are absent):
    "fig_polar_obs_vs_models.png",
    "fig_mlat_vs_activity.png",
    "fig_smoothness_diagnostic.png",
    "fig_piml_ablation.png",
)


def _load_sector(base_dir: Path, dataset_name: str) -> Optional[pd.DataFrame]:
    try:
        return load_combined_processed_dataset(base_dir, dataset_name)
    except FileNotFoundError as exc:
        logger.warning("Missing processed CSV for %s: %s", dataset_name, exc)
        return None


def _load_train_dayside_north_for_plots(base_dir: Path) -> Optional[pd.DataFrame]:
    """Train split only, for thesis OMNI correlation matrix.

    Reads CSV directly so figure generation works on older pandas that lack
    ``to_datetime(..., format='mixed')`` used inside :func:`load_processed_split_frames`.
    """
    path = base_dir / "data" / "processed" / "train_dayside_north.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    return df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)


def _apply_thesis_style(base_dir: Path) -> None:
    apply_publication_style()
    thesis_style = base_dir / "configs" / "thesis.mplstyle"
    if thesis_style.exists():
        plt.style.use(str(thesis_style))


def _discover_best_model_per_sector(base_dir: Path) -> Dict[str, str]:
    """Pick the best regression model per sector based on the merged performance table."""
    table_path = base_dir / "outputs" / "results" / "regression_performance_table.csv"
    if not table_path.exists():
        logger.warning("No regression_performance_table.csv yet; falling back to XGBoost if present.")
        return {}
    df = pd.read_csv(table_path)
    if df.empty or "RMSE" not in df.columns:
        return {}
    best: Dict[str, str] = {}
    ml_models = {"Ridge", "Lasso", "RandomForest", "XGBoost", "MLP_scikit", "MLP_Huber", "MLP"}
    for sector, grp in df.groupby("sector"):
        ml = grp[grp["model"].isin(ml_models)]
        pick_from = ml if not ml.empty else grp
        best[sector] = str(pick_from.sort_values("RMSE").iloc[0]["model"])
    return best


def _load_predictions_with_drivers(
    base_dir: Path,
    sector: str,
    model: str,
    merged_df: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    preds_path = base_dir / "outputs" / "results" / f"regression_predictions_{sector}_{model}.csv"
    if not preds_path.exists():
        logger.warning("Predictions file missing: %s", preds_path)
        return None
    preds = pd.read_csv(preds_path)
    preds["datetime"] = pd.to_datetime(preds["datetime"], format="mixed")
    merged_df = merged_df.copy()
    merged_df["datetime"] = pd.to_datetime(merged_df["datetime"], format="mixed")
    # Drivers are derived from OMNI and are identical for both hemispheres at
    # the same UT, so collapsing per-timestamp duplicates with mean is safe and
    # avoids losing rows in the global sectors where dayside + nightside share
    # timestamps.
    driver_cols: List[str] = []
    for c in ("SYM/H_INDEX_nT", "Newell_Coupling", "BZ__GSM_nT", "5-M_AE_nT"):
        if c in merged_df.columns:
            driver_cols.append(c)
    drivers = (
        merged_df[["datetime", *driver_cols]]
        .groupby("datetime", as_index=False)
        .mean(numeric_only=True)
        .sort_values("datetime")
    )
    preds = preds.sort_values("datetime")
    merged = pd.merge_asof(
        preds, drivers, on="datetime", direction="nearest", tolerance=pd.Timedelta("10min"),
    )
    return merged


def _emit_variant_bonus_artifacts(base_dir: Path, out_dir: Path) -> None:
    """Produce ``fig_variant_bonus_waterfall.{png,pdf}`` + summary CSV.

    Reads the variant performance CSVs produced by ``train_ar_variant`` and
    ``train_b2i_variant``, optionally joins the per-row prediction frames with
    SYM/H drivers to compute storm-stratified bonuses, and writes both the
    figure and a thesis-ready summary table.
    """
    results_dir = base_dir / "outputs" / "results"
    ar_path = results_dir / "ar_ocb_performance.csv"
    b2i_path = results_dir / "b2i_prior_performance.csv"
    if not ar_path.exists() and not b2i_path.exists():
        logger.info("No variant performance CSVs found; skipping variant-bonus figure.")
        return

    ar_df = pd.read_csv(ar_path) if ar_path.exists() else pd.DataFrame()
    b2i_df = pd.read_csv(b2i_path) if b2i_path.exists() else pd.DataFrame()

    lag_sweeps: Dict[str, pd.DataFrame] = {}
    ar_lag_frames = [pd.read_csv(p) for p in glob.glob(str(results_dir / "ar_ocb_lag_sweep_*.csv"))]
    if ar_lag_frames:
        lag_sweeps["AR-OCB"] = pd.concat(ar_lag_frames, ignore_index=True)
    b2i_lag_frames = [pd.read_csv(p) for p in glob.glob(str(results_dir / "b2i_prior_lag_sweep_*.csv"))]
    if b2i_lag_frames:
        lag_sweeps["b2i-prior"] = pd.concat(b2i_lag_frames, ignore_index=True)

    storm_bonus = _try_compute_storm_bonus(base_dir)

    baseline_path = results_dir / "regression_performance.csv"
    baseline_df = pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()

    fig_path = out_dir / "fig_variant_bonus_waterfall.png"
    summary = plot_variant_bonus_waterfall(
        baseline_df=baseline_df,
        ar_df=ar_df,
        b2i_df=b2i_df,
        output_path=fig_path,
        lag_sweeps=lag_sweeps or None,
        storm_bonus=storm_bonus,
    )
    if not summary.empty:
        summary.to_csv(results_dir / "variant_bonus_summary.csv", index=False)
        logger.info("Wrote variant bonus summary with %d rows.", len(summary))


def _try_compute_storm_bonus(base_dir: Path) -> Optional[pd.DataFrame]:
    """Attempt to build the storm-stratified bonus table from prediction CSVs.

    This is best-effort: if we cannot find per-row predictions with SYM/H
    attached, the bottom panel is omitted instead of failing the figure.
    """
    results_dir = base_dir / "outputs" / "results"
    pred_maps: Dict[str, Dict[Tuple[str, str, str], pd.DataFrame]] = {}
    for prefix, variant_name in (("ar_ocb_predictions_", "AR-OCB"), ("b2i_prior_predictions_", "b2i-prior")):
        variant_map: Dict[Tuple[str, str, str], pd.DataFrame] = {}
        for p in glob.glob(str(results_dir / f"{prefix}*.csv")):
            fname = Path(p).stem[len(prefix):]
            # fname is like dayside_north_SW+AUX_Ridge or dayside_north_SW_Ridge
            m = re.match(r"(?P<sector>[a-z_]+?)_(?P<variant>SW\+AUX|SW|AUX)_(?P<model>[A-Za-z0-9_]+)$", fname)
            if not m:
                continue
            df = pd.read_csv(p)
            df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
            variant_map[(m.group("sector"), m.group("model"), m.group("variant"))] = df
        if variant_map:
            pred_maps[variant_name] = variant_map

    if not pred_maps:
        return None

    # Attach SYM/H by sector (load once per sector).
    driver_cache: Dict[str, pd.DataFrame] = {}
    for variant_name, variant_map in pred_maps.items():
        for (sector, model, variant), df in variant_map.items():
            if "SYM/H_INDEX_nT" in df.columns:
                continue
            if sector not in driver_cache:
                merged = _load_sector(base_dir, sector)
                if merged is None:
                    driver_cache[sector] = pd.DataFrame(columns=["datetime", "SYM/H_INDEX_nT"])
                else:
                    merged = merged.copy()
                    merged["datetime"] = pd.to_datetime(merged["datetime"], format="mixed")
                    driver_cache[sector] = (
                        merged[["datetime", "SYM/H_INDEX_nT"]]
                        .dropna()
                        .drop_duplicates("datetime")
                        .sort_values("datetime")
                    )
            drivers = driver_cache[sector]
            if drivers.empty:
                continue
            merged = pd.merge_asof(
                df.sort_values("datetime"), drivers,
                on="datetime", direction="nearest", tolerance=pd.Timedelta("15min"),
            )
            variant_map[(sector, model, variant)] = merged

    try:
        storm = compute_storm_bonus(pred_maps)
    except Exception as exc:  # noqa: BLE001
        logger.warning("compute_storm_bonus failed: %s", exc)
        return None
    if storm.empty:
        return None
    storm.to_csv(base_dir / "outputs" / "results" / "variant_bonus_storm.csv", index=False)
    return storm


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis figures.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-subdir", type=str, default="thesis",
                        help="Subdirectory under outputs/figures for the thesis set.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    cfg = load_config(base_dir / args.config) if (base_dir / args.config).exists() else {"random_seed": 42}
    set_global_seeds(cfg.get("random_seed", 42))
    _apply_thesis_style(base_dir)

    out_dir = base_dir / "outputs" / "figures" / args.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    dayside_north = _load_sector(base_dir, "dayside_north")
    dayside_south = _load_sector(base_dir, "dayside_south")
    nightside_north = _load_sector(base_dir, "nightside_north")
    nightside_south = _load_sector(base_dir, "nightside_south")
    global_north = _load_sector(base_dir, "global_north")
    global_south = _load_sector(base_dir, "global_south")

    # --- 1. MLT histogram (Dayside / Nightside, N vs S) ---
    dayside = pd.concat([d for d in (dayside_north, dayside_south) if d is not None], ignore_index=True) \
        if any(d is not None for d in (dayside_north, dayside_south)) else None
    nightside = pd.concat([d for d in (nightside_north, nightside_south) if d is not None], ignore_index=True) \
        if any(d is not None for d in (nightside_north, nightside_south)) else None
    if dayside is not None and nightside is not None:
        plot_mlt_histogram(dayside, nightside, out_dir / "fig_mlt_histogram.png")
        logger.info("Wrote MLT histogram.")

    # --- 2. Feature correlation matrix (candidate OMNI, dayside_north train) ---
    global_all_frames = [d for d in (global_north, global_south) if d is not None]
    global_all = pd.concat(global_all_frames, ignore_index=True) if global_all_frames else None
    train_dn = _load_train_dayside_north_for_plots(base_dir)
    if train_dn is not None and not train_dn.empty:
        plot_feature_correlation_matrix(
            train_dn,
            out_dir / "fig_feature_correlation_matrix.png",
            features=DEFAULT_CORRELATION_FEATURES,
            title="OMNI feature correlation (Pearson): dayside_north train",
        )
        logger.info("Wrote correlation matrix (dayside_north train, OMNI-only).")
    else:
        logger.warning("Skipping correlation matrix: train_dayside_north not found or empty.")

    # --- 3. Polar MLT x MLat density (N, S) ---
    if global_north is not None and global_south is not None:
        plot_polar_mlt_maglat_density(
            global_north, global_south, out_dir / "fig_polar_mlt_maglat_density.png",
        )
        logger.info("Wrote polar density.")

    # --- 4. Bz southward event panel (representative storm) ---
    if global_all is not None and not global_all.empty:
        plot_bz_southward_event_panel(global_all, out_dir / "fig_bz_storm_event.png")
        logger.info("Wrote Bz storm event panel.")

    # --- 5. Storm-condition overlays for best ML model per sector ---
    best_per_sector = _discover_best_model_per_sector(base_dir)
    if not best_per_sector:
        logger.info("No performance table yet; skipping storm overlays.")
    for sector in DATASET_NAMES:
        merged = _load_sector(base_dir, sector)
        if merged is None:
            continue
        model = best_per_sector.get(sector) or "XGBoost"
        preds = _load_predictions_with_drivers(base_dir, sector, model, merged)
        if preds is None or preds.empty:
            continue
        plot_storm_condition_overlay(
            preds, out_dir / f"fig_storm_overlay_{sector}.png",
            title=f"{sector} / {model}: predicted vs actual |MLat| by storm class",
        )
        plot_storm_scatter_hexbin(
            preds, out_dir / f"fig_storm_hexbin_{sector}.png",
            title=f"{sector} / {model}: predicted vs actual hexbin",
        )
        # 6-panel regression diagnostic (replaces the legacy 1-panel
        # residual-vs-Newell figure that was previously emitted to the same
        # filename). The thesis source includes this PDF directly from
        # ``outputs/figures/thesis/``.
        plot_regression_diagnostics_panel(
            preds, out_dir / f"fig_residual_vs_newell_{sector}.png",
            title=f"{sector} / {model}: residual diagnostics",
        )
        logger.info("Wrote storm overlay trio + residual panel for %s (%s).", sector, model)

    # --- 6. Preprocessing funnel ---
    stats_path = base_dir / "data" / "processed" / "preprocessing_stats.json"
    if stats_path.exists():
        try:
            import json
            with open(stats_path) as f:
                stats = json.load(f)
            plot_preprocessing_funnel(stats, out_dir / "fig_preprocessing_funnel.png")
            logger.info("Wrote preprocessing funnel.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not produce preprocessing funnel: %s", exc)

    # --- 7. Overfitting gap bar ---
    overfit_path = base_dir / "outputs" / "results" / "overfit_diagnostics_regression.csv"
    if overfit_path.exists():
        overfit_df = pd.read_csv(overfit_path)
        plot_overfit_gap_bar(overfit_df, out_dir / "fig_overfit_gap.png")
        logger.info("Wrote overfit gap bar.")
    else:
        logger.info("No overfit diagnostics yet; skipping overfit gap figure.")

    # --- 7b. Variant-bonus waterfall + summary CSV ---
    try:
        _emit_variant_bonus_artifacts(base_dir, out_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not produce variant-bonus figure: %s", exc)

    # --- 7c. Storm mix by split ---
    try:
        sector_frames: Dict[str, pd.DataFrame] = {}
        for sector in DATASET_NAMES:
            df = _load_sector(base_dir, sector)
            if df is not None:
                sector_frames[sector] = df
        if sector_frames:
            plot_storm_mix_by_split(
                sector_frames, out_dir / "fig_storm_mix_by_split.png",
            )
            logger.info("Wrote storm-mix-by-split figure.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not produce storm-mix-by-split: %s", exc)

    # --- 8. Continuous polar OCB plots (3 approaches × storm severity) ---
    polar_perf = render_all_polar_plots(
        base_dir, out_dir,
        storm_buckets=default_storm_buckets(),
    )
    if polar_perf is not None and not polar_perf.empty:
        polar_perf.to_csv(
            base_dir / "outputs" / "results" / "polar_approach_comparison.csv",
            index=False,
        )
        logger.info("Wrote polar approach comparison CSV.")

    # --- 9. Geographic OCB maps (Mercator, storm-severity overlay) ---
    polar_cfg = (cfg.get("polar_plot", {}) or {})
    uts = list(polar_cfg.get("geographic_uts", ["ut_average"]))
    approaches = list(polar_cfg.get("geographic_approaches", ["global", "stitched"]))
    ref_mlat = float(polar_cfg.get("reference_mlat", 73.0))
    try:
        render_all_geographic_plots(
            base_dir, out_dir,
            uts=uts, approaches=approaches, reference_mlat=ref_mlat,
        )
        logger.info("Wrote geographic OCB maps.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not produce geographic plots: %s", exc)

    # --- 10. Classification binning comparison ---
    classification_path = base_dir / "outputs" / "results" / "classification_performance_table.csv"
    if classification_path.exists():
        classification_df = pd.read_csv(classification_path)
        plot_classification_binning_comparison(
            classification_df,
            out_dir / "fig_classification_binning_comparison.png",
        )
        logger.info("Wrote classification binning comparison.")

    _emit_figure_manifest_report(out_dir)

    logger.info("make_plots complete. Figures at %s", out_dir)


def _emit_figure_manifest_report(out_dir: Path) -> None:
    """Cross-check produced figures against ``FIGURE_MANIFEST``.

    Emits warnings for expected files that did not get written and for
    orphan PNG/PDF files that are not in the manifest. The reconciliation
    is written to ``figure_manifest_report.json`` next to the figures so
    CI / the thesis Makefile can fail fast on drift.
    """
    import json as _json

    produced = {p.name for p in out_dir.glob("*.png")}
    expected = set(FIGURE_MANIFEST)
    missing = sorted(expected - produced)
    orphan = sorted(produced - expected)
    for name in missing:
        logger.warning("FIGURE_MANIFEST: expected %s but it was not produced.", name)
    for name in orphan:
        logger.warning("FIGURE_MANIFEST: orphan figure %s (not in manifest).", name)
    report = {
        "expected": sorted(expected),
        "produced": sorted(produced),
        "missing": missing,
        "orphan": orphan,
    }
    with open(out_dir / "figure_manifest_report.json", "w") as f:
        _json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
