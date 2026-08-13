"""Per-model smoothness diagnostic: |d OCB_MLat / d MLT| distribution.

An important failure mode for OCB regressors is predicting boundaries
that are too jagged in MLT, especially when the model has not been
exposed to the physical constraint that the boundary is a smooth
closed curve on the magnetic sphere. This script quantifies smoothness
by differencing the prediction against the MLT coordinate after
sorting within each ten-minute time window. Models that leak
high-frequency structure into MLT will have a long right tail in the
resulting histogram; physics-constrained models (MonotoneXGB,
BayesRidgeSigned, PIML_ECPC) are expected to have narrower
distributions.

Output:
    outputs/figures/thesis/fig_smoothness_diagnostic.{pdf,png}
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

OUT_STEM = FIG_DIR / "fig_smoothness_diagnostic"

MODELS_DEFAULT = [
    "NewellOnly", "XGBoost", "MonotoneXGB", "Stack",
    "BayesRidgeSigned", "Residual-XGB", "PIML_ECPC",
]


def _sector_mlt(sector: str) -> pd.DataFrame:
    candidates = [
        PROCESSED_DIR / f"test_{sector}.csv",
        PROCESSED_DIR / f"{sector}.csv",
    ]
    fp = next((p for p in candidates if p.exists()), None)
    if fp is None:
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    if "ocb_mlt" not in df.columns:
        return pd.DataFrame()
    return (
        df[["datetime", "ocb_mlt"]]
        .dropna()
        .drop_duplicates("datetime")
        .sort_values("datetime")
    )


def _load_predictions(sector: str, model: str) -> pd.DataFrame:
    fp = RESULTS_DIR / f"regression_predictions_{sector}_{model}.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    return df


def _smoothness_per_model(sector: str, model: str) -> np.ndarray:
    mlt = _sector_mlt(sector)
    preds = _load_predictions(sector, model)
    if mlt.empty or preds.empty:
        return np.array([])
    merged = pd.merge_asof(
        preds.sort_values("datetime"), mlt,
        on="datetime", direction="nearest",
        tolerance=pd.Timedelta("10min"),
    ).dropna(subset=["ocb_mlt", "predicted"])
    # Group into 10-minute windows; within each window, sort by MLT and
    # take the finite differences.
    merged["window"] = merged["datetime"].dt.floor("10min")
    diffs: List[np.ndarray] = []
    for _, grp in merged.groupby("window"):
        if len(grp) < 3:
            continue
        g = grp.sort_values("ocb_mlt")
        dmlat = np.diff(g["predicted"].to_numpy())
        dmlt = np.diff(g["ocb_mlt"].to_numpy())
        dmlt = np.where(np.abs(dmlt) < 1e-3, np.nan, dmlt)
        slope = np.abs(dmlat / dmlt)
        slope = slope[np.isfinite(slope)]
        diffs.append(slope)
    if not diffs:
        return np.array([])
    return np.concatenate(diffs)


def main() -> None:
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sector = "global_north"
    per_model: Dict[str, np.ndarray] = {}
    for m in MODELS_DEFAULT:
        vals = _smoothness_per_model(sector, m)
        if vals.size:
            per_model[m] = vals
    if not per_model:
        print("[plot_smoothness_diagnostic] no data; skipping.")
        return

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # Left: histogram / KDE of |d MLat / d MLT|.
    bins = np.linspace(0, 20, 60)
    for m, vals in per_model.items():
        ax.hist(np.clip(vals, 0, 20), bins=bins, histtype="step", lw=1.4, label=m)
    ax.set_xlabel(r"$|\,d\,\mathrm{MLat}\,/\,d\,\mathrm{MLT}\,|$ ($^{\circ}$/h)")
    ax.set_ylabel("Count (log)")
    ax.set_yscale("log")
    ax.set_title(f"Smoothness distribution -- {sector}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # Right: summary boxplot of per-model medians and 95% percentile.
    labels = list(per_model.keys())
    medians = [float(np.nanmedian(v)) for v in per_model.values()]
    p95s = [float(np.nanpercentile(v, 95)) for v in per_model.values()]
    xs = np.arange(len(labels))
    ax2.bar(xs - 0.18, medians, width=0.36, label="median")
    ax2.bar(xs + 0.18, p95s, width=0.36, label="95th pct")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, rotation=30, ha="right")
    ax2.set_ylabel(r"$|\,d\,\mathrm{MLat}\,/\,d\,\mathrm{MLT}\,|$ ($^{\circ}$/h)")
    ax2.set_title("Per-model smoothness summary")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".png"), bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"[plot_smoothness_diagnostic] wrote {OUT_STEM}.pdf / .png")


if __name__ == "__main__":
    main()
