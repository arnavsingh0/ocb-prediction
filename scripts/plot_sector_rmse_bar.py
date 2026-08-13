"""Plot per-sector RMSE bar chart with bootstrap 95% CIs.

Consumes ``outputs/results/regression_performance_table.csv`` and
``outputs/results/bootstrap_ci_regression.csv`` and writes
``outputs/figures/thesis/fig_sector_rmse_bar.{pdf,png}``.

The figure is the headline summary for Chapter 5 of the thesis: it compares
five representative regression families (Stacking ensemble, MLP, XGBoost,
Ridge, and the physics-only NewellOnly baseline) across the six dayside /
nightside / global x North / South sectors, with 95% bootstrap confidence
intervals from the block-bootstrap CSV.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "outputs" / "results"
FIG_DIR = REPO_ROOT / "outputs" / "figures" / "thesis"
STYLE_PATH = REPO_ROOT / "configs" / "thesis.mplstyle"

PERF_PATH = RESULTS_DIR / "regression_performance_table.csv"
BOOT_PATH = RESULTS_DIR / "bootstrap_ci_regression.csv"
OUT_STEM = FIG_DIR / "fig_sector_rmse_bar"

MODELS = ["Stack", "MLP_scikit", "XGBoost", "Ridge", "NewellOnly"]
MODEL_LABELS = {
    "Stack": "Stacking",
    "MLP_scikit": "MLP",
    "XGBoost": "XGBoost",
    "Ridge": "Ridge",
    "NewellOnly": "NewellOnly (physics)",
}
SECTORS = [
    "dayside_north",
    "dayside_south",
    "nightside_north",
    "nightside_south",
    "global_north",
    "global_south",
]
SECTOR_LABELS = {
    "dayside_north": "Dayside N",
    "dayside_south": "Dayside S",
    "nightside_north": "Nightside N",
    "nightside_south": "Nightside S",
    "global_north": "Global N",
    "global_south": "Global S",
}


def _lookup_boot(boot: pd.DataFrame, model: str, sector: str) -> tuple[float, float]:
    """Return (ci_lower, ci_upper) for an RMSE entry, or (nan, nan) if missing."""
    row = boot[
        (boot["model"] == model)
        & (boot["sector"] == sector)
        & (boot["metric"] == "RMSE")
    ]
    if row.empty:
        return (float("nan"), float("nan"))
    r = row.iloc[0]
    return (float(r["ci_lower"]), float(r["ci_upper"]))


def main() -> None:
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))

    perf = pd.read_csv(PERF_PATH)
    boot = pd.read_csv(BOOT_PATH)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    n_models = len(MODELS)
    n_sectors = len(SECTORS)

    fig, ax = plt.subplots(figsize=(11.0, 5.2))

    bar_w = 0.82 / n_models
    x_base = np.arange(n_sectors)

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(n_models)]

    for i, model in enumerate(MODELS):
        rmses = []
        err_lo = []
        err_hi = []
        for sector in SECTORS:
            row = perf[(perf["model"] == model) & (perf["sector"] == sector)]
            if row.empty:
                rmses.append(float("nan"))
                err_lo.append(0.0)
                err_hi.append(0.0)
                continue
            rmse = float(row["RMSE"].iloc[0])
            lo, hi = _lookup_boot(boot, model, sector)
            rmses.append(rmse)
            if np.isnan(lo) or np.isnan(hi):
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                err_lo.append(max(0.0, rmse - lo))
                err_hi.append(max(0.0, hi - rmse))

        x = x_base + (i - (n_models - 1) / 2.0) * bar_w
        ax.bar(
            x,
            rmses,
            bar_w * 0.94,
            color=colors[i],
            edgecolor="black",
            linewidth=0.5,
            label=MODEL_LABELS[model],
            yerr=np.array([err_lo, err_hi]),
            capsize=2.2,
            ecolor="black",
            error_kw={"elinewidth": 0.8},
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels([SECTOR_LABELS[s] for s in SECTORS], rotation=0)
    ax.set_ylabel("Test RMSE [deg MLat]")
    ax.set_title("Per-sector regression RMSE with 95% block-bootstrap CIs")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper left",
        ncol=3,
        frameon=True,
        fontsize="small",
        bbox_to_anchor=(0.00, 1.00),
    )

    ymax = 0.0
    for model in MODELS:
        for sector in SECTORS:
            row = perf[(perf["model"] == model) & (perf["sector"] == sector)]
            if not row.empty:
                ymax = max(ymax, float(row["RMSE"].iloc[0]))
    ax.set_ylim(0, ymax * 1.18)

    fig.tight_layout()

    for ext in ("pdf", "png"):
        out = OUT_STEM.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
