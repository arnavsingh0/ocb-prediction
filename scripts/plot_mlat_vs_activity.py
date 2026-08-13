"""Feng-style monotonicity check: predicted OCB MLat vs. AE and Kp-proxy.

For each model under test the script:

1. Loads ``regression_predictions_{sector}_{model}.csv`` and merges with
   ``data/processed/{sector}.csv`` on ``datetime`` to recover the
   5-minute AE index and SYM/H.
2. Constructs a Kp-proxy ``kp = 2.2 log10(AE+1) + 0.018 |SYM/H| - 2``
   (clipped to [0, 9]).
3. Splits the test set into dawn (MLT in [03, 09]) and dusk
   (MLT in [15, 21]) slices.
4. Plots the median predicted |MLat| in each AE / Kp bin with 25-75%
   percentile bands. A monotone curve (|MLat| decreases as the driver
   increases) is the physical expectation.

Output:
    outputs/figures/thesis/fig_mlat_vs_activity.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "outputs" / "results"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIG_DIR = REPO_ROOT / "outputs" / "figures" / "thesis"
STYLE_PATH = REPO_ROOT / "configs" / "thesis.mplstyle"

OUT_STEM = FIG_DIR / "fig_mlat_vs_activity"

MODELS_DEFAULT = ["NewellOnly", "XGBoost", "MonotoneXGB", "Stack", "PIML_ECPC"]


def _kp_proxy(ae: np.ndarray, symh: np.ndarray) -> np.ndarray:
    ae = np.clip(np.asarray(ae, float), 0.0, None)
    symh = np.asarray(symh, float)
    kp = 2.2 * np.log10(ae + 1.0) + 0.018 * (-symh) - 2.0
    return np.clip(kp, 0.0, 9.0)


def _merge_sector(sector: str, models: List[str]) -> Dict[str, pd.DataFrame]:
    candidates = [
        PROCESSED_DIR / f"test_{sector}.csv",
        PROCESSED_DIR / f"{sector}.csv",
    ]
    fp_proc = next((p for p in candidates if p.exists()), None)
    if fp_proc is None:
        return {}
    proc = pd.read_csv(fp_proc)
    proc["datetime"] = pd.to_datetime(proc["datetime"], format="mixed")
    needed = {"datetime", "ocb_mlt", "5-M_AE_nT", "SYM/H_INDEX_nT"}
    if not needed.issubset(proc.columns):
        return {}
    driver = (
        proc[list(needed)]
        .dropna()
        .drop_duplicates("datetime")
        .sort_values("datetime")
    )
    out: Dict[str, pd.DataFrame] = {}
    for m in models:
        fp = RESULTS_DIR / f"regression_predictions_{sector}_{m}.csv"
        if not fp.exists():
            continue
        preds = pd.read_csv(fp)
        preds["datetime"] = pd.to_datetime(preds["datetime"], format="mixed")
        merged = pd.merge_asof(
            preds.sort_values("datetime"), driver,
            on="datetime", direction="nearest",
            tolerance=pd.Timedelta("10min"),
        ).dropna(subset=["ocb_mlt", "5-M_AE_nT", "SYM/H_INDEX_nT", "predicted"])
        merged["kp_proxy"] = _kp_proxy(merged["5-M_AE_nT"].to_numpy(),
                                        merged["SYM/H_INDEX_nT"].to_numpy())
        merged["abs_pred"] = merged["predicted"].abs()
        out[m] = merged
    return out


def _bin_median(x: np.ndarray, y: np.ndarray, bins: np.ndarray):
    idx = np.digitize(x, bins) - 1
    med = np.full(len(bins) - 1, np.nan)
    lo = np.full(len(bins) - 1, np.nan)
    hi = np.full(len(bins) - 1, np.nan)
    for k in range(len(bins) - 1):
        sel = idx == k
        if np.sum(sel) >= 20:
            med[k] = np.nanmedian(y[sel])
            lo[k] = np.nanpercentile(y[sel], 25)
            hi[k] = np.nanpercentile(y[sel], 75)
    centers = 0.5 * (bins[:-1] + bins[1:])
    return centers, med, lo, hi


def main() -> None:
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sectors = ["global_north", "global_south"]
    merged = {s: _merge_sector(s, MODELS_DEFAULT) for s in sectors}
    if not any(merged.values()):
        print("[plot_mlat_vs_activity] no merged data; skipping.")
        return

    ae_bins = np.linspace(0, 1500, 16)
    kp_bins = np.linspace(0, 9, 10)
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    axes = axes.ravel()
    panels = [
        ("global_north", "dawn", 3, 9,  0, "AE"),
        ("global_north", "dusk", 15, 21, 1, "AE"),
        ("global_north", "dawn", 3, 9,  2, "Kp"),
        ("global_north", "dusk", 15, 21, 3, "Kp"),
    ]
    for sector, slice_name, mlt_lo, mlt_hi, ax_idx, driver in panels:
        ax = axes[ax_idx]
        for ci, (m, df) in enumerate(merged.get(sector, {}).items()):
            mlt_mask = (df["ocb_mlt"] >= mlt_lo) & (df["ocb_mlt"] < mlt_hi)
            sub = df[mlt_mask]
            if sub.empty:
                continue
            x = sub["5-M_AE_nT"].to_numpy() if driver == "AE" else sub["kp_proxy"].to_numpy()
            y = sub["abs_pred"].to_numpy()
            bins = ae_bins if driver == "AE" else kp_bins
            centers, med, lo, hi = _bin_median(x, y, bins)
            ax.plot(centers, med, "-o", lw=1.3, ms=3, color=colors[ci % len(colors)], label=m)
            ax.fill_between(centers, lo, hi, color=colors[ci % len(colors)], alpha=0.12)
        ax.set_title(f"{sector} / {slice_name} MLT ({mlt_lo}-{mlt_hi}h)")
        ax.set_xlabel(f"{driver}" + (" (nT)" if driver == "AE" else " (proxy)"))
        ax.set_ylabel(r"median $|\mathrm{MLat}|$ ($^{\circ}$)")
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(loc="lower left", fontsize=7, ncol=2)
    fig.suptitle("Monotonicity of predicted |MLat| vs. activity index",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".png"), bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"[plot_mlat_vs_activity] wrote {OUT_STEM}.pdf / .png")


if __name__ == "__main__":
    main()
