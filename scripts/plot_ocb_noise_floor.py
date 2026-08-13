"""Quantify the irreducible noise floor of OCB observations.

For each of three upstream-driver bins (Bz GSM, flow speed, SYM/H) we
compute the within-bin standard deviation of |OCB MLat| on the full
dayside_north sector frame (train+val+test). This captures how much
boundary-position variability survives even when upstream drivers are
matched: it is the empirical aleatory floor below which no point
regressor on these inputs can go on this sector.

Outputs
-------
- outputs/diagnostics/ocb_noise_floor.csv
    Per-bin rows: driver, bin_center, n, abs_mlat_std, abs_mlat_median,
    abs_mlat_iqr.
- outputs/figures/thesis/fig_ocb_noise_floor.{pdf,png}
    Two-panel figure: (a) histogram of within-bin std across all bins with
    >= MIN_COUNT crossings, with the global median marked; (b) within-bin
    std as a function of SYM/H bin (storm-time stratification).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DIAGNOSTICS_DIR = REPO_ROOT / "outputs" / "diagnostics"
FIG_DIR = REPO_ROOT / "outputs" / "figures" / "thesis"

SECTOR = "dayside_north"
MIN_COUNT = 50

BIN_SPECS = [
    {
        "driver": "BZ__GSM_nT",
        "label": r"$B_z$ (GSM) [nT]",
        "bins": np.arange(-15, 15 + 1, 1.0),
    },
    {
        "driver": "FLOW_SPEED__GSE_km/s",
        "label": "Flow speed [km/s]",
        "bins": np.arange(250, 900 + 1, 50.0),
    },
    {
        "driver": "SYM/H_INDEX_nT",
        "label": "SYM/H [nT]",
        "bins": np.arange(-150, 60 + 1, 10.0),
    },
]


def load_sector_frame(sector: str) -> pd.DataFrame:
    parts = []
    for split in ("train", "val", "test"):
        parts.append(
            pd.read_csv(PROCESSED_DIR / f"{split}_{sector}.csv", low_memory=False)
        )
    return pd.concat(parts, ignore_index=True)


def compute_bin_stats(df: pd.DataFrame, driver: str, bins: np.ndarray) -> pd.DataFrame:
    """Bin |ocb_mlat| by driver value and return per-bin stats."""
    sub = df.dropna(subset=[driver, "ocb_mlat"]).copy()
    sub["abs_mlat"] = sub["ocb_mlat"].abs()
    sub["bin_idx"] = np.digitize(sub[driver].to_numpy(), bins) - 1
    valid = (sub["bin_idx"] >= 0) & (sub["bin_idx"] < len(bins) - 1)
    sub = sub.loc[valid]
    rows = []
    for idx, grp in sub.groupby("bin_idx"):
        n = len(grp)
        if n < MIN_COUNT:
            continue
        center = 0.5 * (bins[idx] + bins[idx + 1])
        q25, q75 = np.percentile(grp["abs_mlat"], [25, 75])
        rows.append(
            {
                "driver": driver,
                "bin_low": float(bins[idx]),
                "bin_high": float(bins[idx + 1]),
                "bin_center": float(center),
                "n": int(n),
                "abs_mlat_std": float(grp["abs_mlat"].std(ddof=1)),
                "abs_mlat_median": float(grp["abs_mlat"].median()),
                "abs_mlat_iqr": float(q75 - q25),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_sector_frame(SECTOR)
    print(f"[info] loaded {len(df):,} rows from {SECTOR} (train+val+test)")

    all_stats = pd.concat(
        [compute_bin_stats(df, spec["driver"], spec["bins"]) for spec in BIN_SPECS],
        ignore_index=True,
    )
    out_csv = DIAGNOSTICS_DIR / "ocb_noise_floor.csv"
    all_stats.to_csv(out_csv, index=False)
    print(f"[ok] wrote {out_csv} ({len(all_stats)} bins, "
          f"min_count={MIN_COUNT})")

    median_std = all_stats["abs_mlat_std"].median()
    p25_std, p75_std = np.percentile(all_stats["abs_mlat_std"], [25, 75])
    print(
        f"[noise floor] median within-bin std of |MLat| = {median_std:.2f} deg "
        f"(IQR {p25_std:.2f}-{p75_std:.2f} deg)"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.hist(all_stats["abs_mlat_std"], bins=20, color="#4477aa", edgecolor="black", alpha=0.85)
    ax.axvline(median_std, color="#cc3311", linestyle="--", linewidth=1.5,
               label=f"median = {median_std:.2f}$^\\circ$")
    ax.set_xlabel(r"Within-bin std of $|\mathrm{MLat}|$ (deg)")
    ax.set_ylabel("Number of upstream-driver bins")
    ax.set_title("(a) Distribution of within-bin scatter")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    symh = all_stats[all_stats["driver"] == "SYM/H_INDEX_nT"].sort_values("bin_center")
    ax.plot(
        symh["bin_center"], symh["abs_mlat_std"],
        marker="o", color="#228833", linewidth=1.4,
        label="within-bin std",
    )
    ax.set_xlabel("SYM/H bin centre (nT)")
    ax.set_ylabel(r"Within-bin std of $|\mathrm{MLat}|$ (deg)")
    ax.set_title("(b) Storm-time noise stratification")
    ax.axvline(-50, color="#bb5566", linestyle=":", linewidth=1.0, alpha=0.7,
               label="storm threshold (SYM/H = -50 nT)")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"OCB irreducible noise floor on {SECTOR} (n_rows = {len(df):,}, "
        f"min_bin_count = {MIN_COUNT})",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    pdf_path = FIG_DIR / "fig_ocb_noise_floor.pdf"
    png_path = FIG_DIR / "fig_ocb_noise_floor.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"[ok] wrote {pdf_path}")
    print(f"[ok] wrote {png_path}")

    readme_lines = [
        "# Diagnostics auxiliary data",
        "",
        "This folder holds small CSV / Markdown artefacts produced for the v3 "
        "thesis-revision audit. None of them is on the model-training critical path.",
        "",
        "## Files",
        "",
        "- `ocb_lat_range.csv` --- per-sector OCB |MLat| extrema, percentiles, "
        "and SymH-stratified medians. Produced by "
        "`scripts/diagnose_ocb_lat_range.py`.",
        "- `feature_family_shap_shares.csv` --- aggregated SHAP shares "
        "(solar-wind / geomag-index / cyclical-time) per sector. Also "
        "from `scripts/diagnose_ocb_lat_range.py`.",
        "- `correlation_matrix_dayside_north_train.csv` --- Pearson correlation "
        "of the core OMNI + `dFMP_dt` features on the dayside_north training "
        "split (Section 3.3 of the thesis). Also from "
        "`scripts/diagnose_ocb_lat_range.py`.",
        "- `ocb_noise_floor.csv` --- per-bin within-bin standard deviation of "
        "|OCB MLat| stratified by three upstream drivers (`B_z` GSM, flow "
        "speed, SYM/H). Produced by `scripts/plot_ocb_noise_floor.py`.",
        "",
        "## Headline numbers",
        "",
        f"- Median within-bin std of |MLat| on `{SECTOR}` "
        f"(n_rows={len(df):,}, min_bin_count={MIN_COUNT}, drivers={{Bz, V, SYM/H}}): "
        f"**{median_std:.2f} deg** (IQR {p25_std:.2f}-{p75_std:.2f} deg).",
        "",
        "These numbers feed the noise-floor paragraph and Figure 5.3 (new) of "
        "the thesis. Re-run the two scripts above to regenerate.",
        "",
    ]
    readme_path = DIAGNOSTICS_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines))
    print(f"[ok] wrote {readme_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
