"""Regenerate the 6-panel residual diagnostic figures for the thesis.

This is a focused entry point that does not require running the whole
``make_plots.py`` pipeline. It uses the Stack model's predictions per
sector (the headline regression model in the thesis) and merges in the
processed-sector Newell coupling column so panel (b) is informative.

Outputs:

* ``outputs/figures/thesis/fig_residual_vs_newell_<sector>.{pdf,png}``
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ocb.visualization.figures import apply_publication_style  # noqa: E402
from ocb.visualization.thesis_plots import plot_regression_diagnostics_panel  # noqa: E402


SECTORS = ("dayside_north", "nightside_north")
MODEL = "Stack"
TOLERANCE = pd.Timedelta("10min")
DRIVER_COLS = ("SYM/H_INDEX_nT", "Newell_Coupling", "BZ__GSM_nT", "5-M_AE_nT")


def load_processed_sector(sector: str) -> pd.DataFrame:
    parts = []
    for split in ("train", "val", "test"):
        path = REPO_ROOT / "data" / "processed" / f"{split}_{sector}.csv"
        if path.exists():
            parts.append(pd.read_csv(path, low_memory=False))
    out = pd.concat(parts, ignore_index=True)
    out["datetime"] = pd.to_datetime(out["datetime"], format="mixed")
    return out


def merge_preds_with_drivers(sector: str, model: str) -> pd.DataFrame:
    pred_path = REPO_ROOT / "outputs" / "results" / f"regression_predictions_{sector}_{model}.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"missing predictions file: {pred_path}")
    preds = pd.read_csv(pred_path)
    preds["datetime"] = pd.to_datetime(preds["datetime"], format="mixed")
    preds = preds.sort_values("datetime")

    sector_df = load_processed_sector(sector)
    keep_cols = ["datetime"] + [c for c in DRIVER_COLS if c in sector_df.columns]
    drivers = (
        sector_df[keep_cols]
        .groupby("datetime", as_index=False)
        .mean(numeric_only=True)
        .sort_values("datetime")
    )
    merged = pd.merge_asof(
        preds, drivers, on="datetime", direction="nearest", tolerance=TOLERANCE
    )
    return merged


def main() -> int:
    apply_publication_style()
    out_root = REPO_ROOT / "outputs" / "figures" / "thesis"
    out_root.mkdir(parents=True, exist_ok=True)
    for sector in SECTORS:
        merged = merge_preds_with_drivers(sector, MODEL)
        nrow = len(merged)
        nc_present = int(merged.get("Newell_Coupling", pd.Series(dtype=float)).notna().sum())
        print(f"[info] sector={sector} model={MODEL} rows={nrow:,} "
              f"newell_present={nc_present:,}")
        out_path = out_root / f"fig_residual_vs_newell_{sector}.png"
        plot_regression_diagnostics_panel(
            merged, out_path,
            title=f"{sector} / {MODEL}",
        )
        print(f"[ok] wrote {out_path.with_suffix('.pdf')} (+ .png)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
