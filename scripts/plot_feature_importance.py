"""Plot per-sector feature-importance bar charts for the thesis.

Consumes ``outputs/results/feature_importance.csv`` (produced by
``scripts/evaluate.py``) and writes six per-sector figures
``outputs/figures/thesis/fig_feature_importance_{sector}.{pdf,png}``
plus a consolidated ``fig_feature_importance_panel.{pdf,png}`` grid.

Each per-sector figure shows the top-15 features by mean-absolute SHAP
value, overlaid with Mean Decrease in Impurity (MDI) and permutation
importance bars for the same features on a secondary axis.  The panel
figure is a compact 2x3 grid of just the top-10 SHAP bars, used as the
single headline plot for Section 5.6 of the thesis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "outputs" / "results" / "feature_importance.csv"
FIG_DIR = REPO_ROOT / "outputs" / "figures" / "thesis"
STYLE_PATH = REPO_ROOT / "configs" / "thesis.mplstyle"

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

TOP_K_FULL = 15
TOP_K_PANEL = 10


def _pretty_feature(name: str) -> str:
    """Compact LaTeX-friendly-ish label for matplotlib axis ticks."""
    replacements = {
        "5-M_AE_nT": "AE",
        "5-M_AL-INDEX_nT": "AL",
        "5-M_AU-INDEX_nT": "AU",
        "5-M_PC(N)-INDEX_": "PC(N)",
        "SYM/H_INDEX_nT": "SYM/H",
        "BZ__GSM_nT": "Bz",
        "BY__GSM_nT": "By",
        "BX__GSE_nT": "Bx",
        "MAG_AVG_B-VECTOR_nT": "|B|",
        "FLOW_SPEED__GSE_km/s": "Vsw",
        "VX_VELOCITY__GSE_km/s": "Vx",
        "VY_VELOCITY__GSE_km/s": "Vy",
        "VZ_VELOCITY__GSE_km/s": "Vz",
        "PROTON_DENSITY_n/cc": "np",
        "FLOW_PRESSURE_nPa": "Pdyn",
        "TIMESHIFT_seconds": "timeshift",
        "Newell_Coupling": "Newell",
        "Newell_60min_mean": "<Newell>60min",
        "epsilon_60min_mean": "<eps>60min",
        "Akasofu_epsilon": "eps",
        "IMF_clock_sin": "sin(thetac)",
        "IMF_clock_cos": "cos(thetac)",
        "solar_wind_lead_minutes": "sw_lead",
    }
    base = replacements.get(name, name)
    base = base.replace("_lag_", " @lag ")
    base = base.replace("_", " ")
    return base


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    m = np.nanmax(np.abs(x))
    return x / m if m > 0 else x


def _plot_single_sector(df_s: pd.DataFrame, sector: str, out_stem: Path) -> None:
    top = df_s.nlargest(TOP_K_FULL, "shap_mean_abs").iloc[::-1].reset_index(drop=True)
    labels = [_pretty_feature(f) for f in top["feature"]]
    shap_vals = top["shap_mean_abs"].to_numpy()
    mdi_vals = top["mdi"].to_numpy()
    perm_vals = top["perm_mean"].to_numpy()

    y = np.arange(len(top))

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    bar_h = 0.28

    ax.barh(
        y - bar_h,
        _norm(shap_vals),
        height=bar_h,
        color="#4C72B0",
        label=r"SHAP $\langle|\phi|\rangle$",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.barh(
        y,
        _norm(mdi_vals),
        height=bar_h,
        color="#DD8452",
        label="MDI",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.barh(
        y + bar_h,
        _norm(perm_vals),
        height=bar_h,
        color="#55A868",
        label="Permutation",
        edgecolor="black",
        linewidth=0.4,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Relative importance (per-metric max-normalised)")
    ax.set_title(f"Feature importance -- {SECTOR_LABELS[sector]}")
    ax.axvline(0.0, color="black", linewidth=0.6)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, fontsize="small")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = out_stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"wrote {out}")
    plt.close(fig)


def _plot_panel(df: pd.DataFrame, out_stem: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4), sharex=False)
    for ax, sector in zip(axes.flat, SECTORS):
        sub = df[df["sector"] == sector]
        top = sub.nlargest(TOP_K_PANEL, "shap_mean_abs").iloc[::-1].reset_index(drop=True)
        labels = [_pretty_feature(f) for f in top["feature"]]
        vals = top["shap_mean_abs"].to_numpy()
        ax.barh(
            np.arange(len(top)),
            vals,
            color="#4C72B0",
            edgecolor="black",
            linewidth=0.4,
        )
        ax.set_yticks(np.arange(len(top)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel(r"SHAP $\langle|\phi|\rangle$ [deg MLat]", fontsize=8)
        ax.set_title(SECTOR_LABELS[sector], fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=7)

    fig.suptitle("Per-sector top-10 SHAP feature importance (XGBoost)", y=1.01, fontsize=12)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = out_stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"wrote {out}")
    plt.close(fig)


def main() -> None:
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    df = pd.read_csv(RESULTS)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for sector in SECTORS:
        sub = df[df["sector"] == sector]
        if sub.empty:
            continue
        _plot_single_sector(sub, sector, FIG_DIR / f"fig_feature_importance_{sector}")
    _plot_panel(df, FIG_DIR / "fig_feature_importance_panel")


if __name__ == "__main__":
    main()
