"""Thesis-quality figures.

Recreates the three figures supplied with the thesis (MLT histograms,
feature correlation matrix, polar MLT x MLat density) and adds
physics-motivated diagnostics overlaid on space-weather storm-condition buckets.

All figures are saved via :func:`ocb.visualization.figures.save_current_figure`
as both PNG and PDF at publication DPI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm

from ocb.visualization.figures import save_current_figure

logger = logging.getLogger(__name__)


# Candidate OMNI channels for the thesis correlation matrix (Ch.~3), in an
# order that groups IMF magnitude/components, bulk plasma, indices, then dFMP/dt.
# Must match ``train_dayside_north`` processed columns from ``merge_data``.
DEFAULT_CORRELATION_FEATURES: List[str] = [
    "MAG_AVG_B-VECTOR_nT",
    "BX__GSE_nT",
    "BY__GSM_nT",
    "BZ__GSM_nT",
    "FLOW_SPEED__GSE_km/s",
    "VX_VELOCITY__GSE_km/s",
    "VY_VELOCITY__GSE_km/s",
    "VZ_VELOCITY__GSE_km/s",
    "PROTON_DENSITY_n/cc",
    "FLOW_PRESSURE_nPa",
    "5-M_AE_nT",
    "5-M_AL-INDEX_nT",
    "SYM/H_INDEX_nT",
    "5-M_PC(N)-INDEX_",
    "dFMP_dt",
]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _northern_mask(df: pd.DataFrame) -> pd.Series:
    if "is_northern_hemisphere" in df.columns:
        return df["is_northern_hemisphere"] == 1
    return df["ocb_mlat"] > 0


def classify_storm(sym_h: pd.Series, buckets: Dict[str, Tuple[float, float]]) -> pd.Series:
    """Classify |SYM/H| rows into storm buckets: quiet, moderate, strong."""
    magnitude = sym_h.abs()
    labels = pd.Series(["other"] * len(magnitude), index=magnitude.index, name="storm_class")
    for name, (lo, hi) in buckets.items():
        mask = (magnitude >= lo) & (magnitude < hi)
        labels.loc[mask] = name
    return labels


def default_storm_buckets() -> Dict[str, Tuple[float, float]]:
    return {"quiet": (0.0, 20.0), "moderate": (20.0, 50.0), "strong": (50.0, 1.0e4)}


# ---------------------------------------------------------------------------
# 1. MLT histograms (dayside / nightside, N vs S overlay)
# ---------------------------------------------------------------------------


def plot_mlt_histogram(
    dayside_df: pd.DataFrame,
    nightside_df: pd.DataFrame,
    output_path: Path,
    mlt_col: str = "ocb_mlt",
    bins: int = 96,
    title_prefix: str = "Histogram of MLT",
) -> None:
    """Side-by-side dayside / nightside MLT histograms with N vs S overlay."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, df, label in zip(axes, [dayside_df, nightside_df], ["Dayside", "Nightside"]):
        if df is None or df.empty or mlt_col not in df.columns:
            ax.set_visible(False)
            continue
        north = df.loc[_northern_mask(df), mlt_col].dropna()
        south = df.loc[~_northern_mask(df), mlt_col].dropna()
        ax.hist(north, bins=bins, range=(0, 24), alpha=0.6, label="Northern", color="#4C78A8")
        ax.hist(south, bins=bins, range=(0, 24), alpha=0.6, label="Southern", color="#F58518")
        ax.set_title(f"{title_prefix} ({label})")
        ax.set_xlabel("MLT")
        ax.set_ylabel("Frequency")
        ax.set_xlim(0, 24)
        ax.legend(loc="best")
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Feature correlation matrix
# ---------------------------------------------------------------------------


def plot_feature_correlation_matrix(
    df: pd.DataFrame,
    output_path: Path,
    features: Optional[Sequence[str]] = None,
    method: str = "pearson",
    title: str = "Feature Correlation Matrix",
) -> None:
    feats = list(features or DEFAULT_CORRELATION_FEATURES)
    available = [c for c in feats if c in df.columns]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        logger.warning("Correlation matrix: missing columns %s", missing)
    if len(available) < 2:
        logger.warning("Correlation matrix: too few columns available (%d).", len(available))
        return
    corr = df[available].corr(method=method, numeric_only=True)
    n = len(available)
    fig, ax = plt.subplots(figsize=(max(10, 0.55 * n), max(8, 0.5 * n)))
    ann_fs = max(6.0, min(9.0, 95.0 / n))
    tick_fs = max(7.0, min(9.0, 110.0 / n))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        annot_kws={"fontsize": ann_fs},
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title)
    ax.tick_params(axis="both", labelsize=tick_fs)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Polar MLT x MLat density (N, S)
# ---------------------------------------------------------------------------


def plot_polar_mlt_maglat_density(
    north_df: pd.DataFrame,
    south_df: pd.DataFrame,
    output_path: Path,
    mlt_col: str = "ocb_mlt",
    mlat_col: str = "ocb_mlat",
    mlat_min: float = 60.0,
    mlat_max: float = 90.0,
    bins_mlt: int = 72,
    bins_lat: int = 40,
    cmap: str = "turbo",
) -> None:
    """Polar plots of observation density (azimuth=MLT, radius=|MLat|)."""
    fig = plt.figure(figsize=(14, 6.5))
    axes = [fig.add_subplot(1, 2, i + 1, projection="polar") for i in range(2)]

    mesh_ref = None
    for ax, df, title in zip(axes, [north_df, south_df], ["Northern Hemisphere", "Southern Hemisphere"]):
        if df is None or df.empty:
            ax.set_title(f"{title}\n(no data)")
            continue
        mlt = df[mlt_col].to_numpy()
        abs_lat = np.abs(df[mlat_col].to_numpy())
        mask = np.isfinite(mlt) & np.isfinite(abs_lat) & (abs_lat >= mlat_min) & (abs_lat <= mlat_max)
        mlt, abs_lat = mlt[mask], abs_lat[mask]
        # Azimuth: convert MLT hours to radians with 0h at top, increasing clockwise (standard auroral view).
        theta = (mlt / 24.0) * 2.0 * np.pi
        # Radius axis runs from pole (r=0 at mlat=90) outward to equator (mlat_min).
        r = mlat_max - abs_lat
        theta_edges = np.linspace(0, 2 * np.pi, bins_mlt + 1)
        r_edges = np.linspace(0, mlat_max - mlat_min, bins_lat + 1)
        counts, _, _ = np.histogram2d(theta, r, bins=[theta_edges, r_edges])
        T, R = np.meshgrid(theta_edges, r_edges, indexing="ij")
        # Use log norm so sparse bins stay visible; mask empty bins.
        masked = np.ma.masked_where(counts == 0, counts)
        mesh_ref = ax.pcolormesh(T, R, masked, cmap=cmap, shading="auto",
                                 norm=LogNorm(vmin=max(1, counts.min() or 1), vmax=max(2, counts.max())))
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_title(title, pad=20)
        # Radial ticks labeled with |MLat|.
        ticks = [mlat_max - v for v in (60, 70, 80)]
        ticks = [max(0, t) for t in ticks if 0 <= t <= (mlat_max - mlat_min)]
        ax.set_rticks(ticks)
        ax.set_yticklabels([f"{int(mlat_max - t)}\u00b0" for t in ticks])
        ax.set_xticks(np.linspace(0, 2 * np.pi, 12, endpoint=False))
        ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
        ax.grid(True, alpha=0.3)
    if mesh_ref is not None:
        cbar = fig.colorbar(mesh_ref, ax=axes, orientation="vertical", shrink=0.7, pad=0.08)
        cbar.set_label("Number of recorded observations")
    fig.suptitle("OCB observation density", fontsize=14)
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Storm-condition overlays (actual vs predicted, predicted vs actual hexbin,
#    residual vs Newell coupling)
# ---------------------------------------------------------------------------


def _compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.nanmean(diff * diff)))


def plot_storm_condition_overlay(
    predictions_df: pd.DataFrame,
    output_path: Path,
    sym_h_col: str = "SYM/H_INDEX_nT",
    buckets: Optional[Dict[str, Tuple[float, float]]] = None,
    title: str = "Predicted vs observed |MLat| by storm condition",
    max_points_per_panel: int = 4000,
) -> None:
    """Time-series overlay of actual vs predicted |MLat| split by storm class.

    ``predictions_df`` must include columns: datetime, actual, predicted, and
    the SYM/H bucket column.
    """
    required = {"datetime", "actual", "predicted", sym_h_col}
    missing = required - set(predictions_df.columns)
    if missing:
        logger.warning("plot_storm_condition_overlay: missing columns %s", missing)
        return
    buckets = buckets or default_storm_buckets()
    df = predictions_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    df["storm_class"] = classify_storm(df[sym_h_col], buckets)
    df = df.dropna(subset=["actual", "predicted"])

    names = list(buckets.keys())
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 3.2 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        sub = df[df["storm_class"] == name]
        if sub.empty:
            ax.set_title(f"{name} (no samples)")
            ax.axis("off")
            continue
        if len(sub) > max_points_per_panel:
            sub = sub.sample(max_points_per_panel, random_state=42).sort_values("datetime")
        rmse = _compute_rmse(sub["actual"].to_numpy(), sub["predicted"].to_numpy())
        ax.scatter(sub["datetime"], np.abs(sub["actual"]), s=4, alpha=0.4, label="Actual |MLat|", color="#1f77b4")
        ax.scatter(sub["datetime"], np.abs(sub["predicted"]), s=4, alpha=0.4, label="Predicted |MLat|", color="#d62728")
        ax.set_ylabel("|MLat| (deg)")
        ax.set_title(f"{name.title()} storm  (RMSE = {rmse:.2f}\u00b0, n = {len(sub):,})")
        ax.legend(loc="best", markerscale=2)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.suptitle(title)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


def plot_storm_scatter_hexbin(
    predictions_df: pd.DataFrame,
    output_path: Path,
    sym_h_col: str = "SYM/H_INDEX_nT",
    buckets: Optional[Dict[str, Tuple[float, float]]] = None,
    title: str = "Predicted vs actual |MLat| (hexbin)",
) -> None:
    required = {"actual", "predicted", sym_h_col}
    missing = required - set(predictions_df.columns)
    if missing:
        logger.warning("plot_storm_scatter_hexbin: missing columns %s", missing)
        return
    buckets = buckets or default_storm_buckets()
    df = predictions_df.copy()
    df["storm_class"] = classify_storm(df[sym_h_col], buckets)
    df = df.dropna(subset=["actual", "predicted"])

    names = list(buckets.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 5), sharex=True, sharey=True)
    if len(names) == 1:
        axes = [axes]
    all_lo = float(np.nanmin([df["actual"].min(), df["predicted"].min()]))
    all_hi = float(np.nanmax([df["actual"].max(), df["predicted"].max()]))
    for ax, name in zip(axes, names):
        sub = df[df["storm_class"] == name]
        if sub.empty:
            ax.set_title(f"{name}\n(no samples)")
            ax.axis("off")
            continue
        hb = ax.hexbin(sub["actual"], sub["predicted"], gridsize=40, mincnt=1, bins="log", cmap="viridis")
        ax.plot([all_lo, all_hi], [all_lo, all_hi], color="red", linestyle="--", linewidth=1)
        rmse = _compute_rmse(sub["actual"].to_numpy(), sub["predicted"].to_numpy())
        corr = float(np.corrcoef(sub["actual"], sub["predicted"])[0, 1])
        ax.set_title(f"{name.title()}  (RMSE {rmse:.2f}\u00b0, r {corr:.2f}, n {len(sub):,})")
        ax.set_xlabel("Actual |MLat|")
        ax.set_ylabel("Predicted |MLat|")
        fig.colorbar(hb, ax=ax, shrink=0.9, label="log(count)")
    fig.suptitle(title)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


def _panel_label(ax: plt.Axes, text: str) -> None:
    """Annotate a subplot with its `(a)`-style sub-panel label."""
    ax.text(
        0.02, 0.97, text, transform=ax.transAxes,
        fontsize=11, fontweight="bold", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                  edgecolor="#888888", alpha=0.85),
    )


def plot_regression_diagnostics_panel(
    predictions_df: pd.DataFrame,
    output_path: Path,
    title: str,
    coupling_col: str = "Newell_Coupling",
    max_autocorr_lag: int = 60,
) -> None:
    """Six-panel regression diagnostic for the residual figures.

    Panels:
      (a) Residual vs. predicted
      (b) Residual vs. Newell coupling
      (c) Residual histogram with Gaussian overlay
      (d) Q-Q normal plot
      (e) |residual| vs. |predicted| + Breusch--Pagan p-value
      (f) Residual autocorrelation (lag in samples)

    The Newell coupling column (panel (b)) may be missing from the merged
    prediction frame; in that case the panel reports the omission instead of
    breaking the figure.
    """
    from ocb.visualization.figures import _breusch_pagan_pvalue

    df = predictions_df.dropna(subset=["actual", "predicted"]).copy()
    if df.empty:
        logger.warning("plot_regression_diagnostics_panel: empty prediction frame, skipping %s",
                       output_path)
        return
    residuals = (df["actual"].to_numpy() - df["predicted"].to_numpy()).astype(float)
    predicted = df["predicted"].to_numpy().astype(float)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # (a) Residual vs Predicted
    ax = axes[0, 0]
    ax.scatter(predicted, residuals, s=4, alpha=0.18, color="#2b8cbe")
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted |MLat| (deg)")
    ax.set_ylabel("Residual (actual - predicted, deg)")
    ax.set_title("Residual vs. predicted")
    ax.grid(True, alpha=0.3)
    _panel_label(ax, "(a)")

    # (b) Residual vs Newell coupling
    ax = axes[0, 1]
    if coupling_col in df.columns and df[coupling_col].notna().any():
        nc = df[coupling_col].to_numpy().astype(float)
        mask = np.isfinite(nc)
        ax.scatter(nc[mask], residuals[mask], s=4, alpha=0.18, color="#1b9e77")
        ax.axhline(0.0, color="red", linestyle="--", linewidth=1)
        # Rolling mean overlay for trend.
        order = np.argsort(nc[mask])
        nc_sorted = nc[mask][order]
        res_sorted = residuals[mask][order]
        if len(res_sorted) > 40:
            window = max(20, len(res_sorted) // 100)
            rolling = (
                pd.Series(res_sorted)
                .rolling(window, center=True, min_periods=1)
                .mean()
                .to_numpy()
            )
            ax.plot(nc_sorted, rolling, color="black", linewidth=1.5,
                    label=f"rolling mean (w={window})")
            ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.set_xlabel(r"Newell coupling $v^{4/3}\,B_T^{2/3}\,\sin^{8/3}(\theta_c/2)$")
    else:
        ax.text(0.5, 0.5, f"'{coupling_col}' not available",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color="#888888")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_ylabel("Residual (deg)")
    ax.set_title("Residual vs. Newell coupling")
    ax.grid(True, alpha=0.3)
    _panel_label(ax, "(b)")

    # (c) Residual histogram with Gaussian overlay
    ax = axes[0, 2]
    finite_res = residuals[np.isfinite(residuals)]
    if finite_res.size:
        counts, bin_edges, _ = ax.hist(
            finite_res, bins=60, color="#7570b3", alpha=0.75, edgecolor="black"
        )
        mu = float(np.mean(finite_res))
        sigma = float(np.std(finite_res, ddof=1)) if finite_res.size > 1 else 0.0
        if sigma > 0:
            xs = np.linspace(finite_res.min(), finite_res.max(), 300)
            bin_width = bin_edges[1] - bin_edges[0]
            gauss = (
                len(finite_res) * bin_width
                * (1.0 / (sigma * np.sqrt(2.0 * np.pi)))
                * np.exp(-0.5 * ((xs - mu) / sigma) ** 2)
            )
            ax.plot(xs, gauss, color="red", linewidth=1.5,
                    label=fr"$\mathcal{{N}}(\mu={mu:.2f},\,\sigma={sigma:.2f})$")
            ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_xlabel("Residual (deg)")
    ax.set_ylabel("Count")
    ax.set_title("Residual histogram + Gaussian overlay")
    ax.grid(True, alpha=0.3)
    _panel_label(ax, "(c)")

    # (d) Q-Q normal plot
    ax = axes[1, 0]
    sorted_res = np.sort(finite_res)
    n = sorted_res.size
    if n > 1:
        probs = (np.arange(1, n + 1) - 0.5) / n
        from scipy.special import erfinv  # type: ignore
        theoretical = np.sqrt(2.0) * erfinv(2.0 * probs - 1.0)
        ax.scatter(theoretical, sorted_res, s=4, alpha=0.4, color="#d95f02")
        slope = float(np.std(sorted_res, ddof=1)) if n > 1 else 1.0
        intercept = float(np.mean(sorted_res))
        lo, hi = float(theoretical.min()), float(theoretical.max())
        ax.plot([lo, hi], [lo * slope + intercept, hi * slope + intercept],
                color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Standard normal quantile")
    ax.set_ylabel("Sample residual quantile (deg)")
    ax.set_title("Q-Q normal plot")
    ax.grid(True, alpha=0.3)
    _panel_label(ax, "(d)")

    # (e) |residual| vs |predicted| with Breusch-Pagan p-value
    ax = axes[1, 1]
    abs_res = np.abs(residuals)
    abs_pred = np.abs(predicted)
    ax.scatter(abs_pred, abs_res, s=4, alpha=0.18, color="#e7298a")
    bp_p = _breusch_pagan_pvalue(predicted, residuals)
    bp_text = f"Breusch-Pagan p = {bp_p:.3g}" if np.isfinite(bp_p) else "Breusch-Pagan p = N/A"
    ax.set_xlabel("|Predicted| (deg)")
    ax.set_ylabel("|Residual| (deg)")
    ax.set_title("|residual| vs. |predicted|")
    ax.grid(True, alpha=0.3)
    ax.text(0.98, 0.97, bp_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="#888888", alpha=0.85))
    _panel_label(ax, "(e)")

    # (f) Residual autocorrelation
    ax = axes[1, 2]
    if finite_res.size > max_autocorr_lag + 2:
        x = finite_res - finite_res.mean()
        denom = float(np.dot(x, x))
        if denom > 0:
            full = np.correlate(x, x, mode="full") / denom
            mid = full.size // 2
            lags = np.arange(0, max_autocorr_lag + 1)
            acf = full[mid:mid + max_autocorr_lag + 1]
            ax.stem(lags, acf, basefmt=" ", linefmt="#1b7837", markerfmt="o")
            # 95% confidence interval band under white-noise null.
            ci = 1.96 / np.sqrt(finite_res.size)
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.axhline(ci, color="red", linestyle=":", linewidth=1.0,
                       label=f"95% CI = $\\pm${ci:.3f}")
            ax.axhline(-ci, color="red", linestyle=":", linewidth=1.0)
            ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_xlabel("Lag (samples)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title(f"Residual autocorrelation (lags 0--{max_autocorr_lag})")
    ax.grid(True, alpha=0.3)
    _panel_label(ax, "(f)")

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    full_title = f"{title}  -  RMSE = {rmse:.2f} deg"
    fig.suptitle(full_title, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_current_figure(output_path)
    plt.close(fig)


def plot_residual_vs_newell_coupling(
    predictions_df: pd.DataFrame,
    output_path: Path,
    coupling_col: str = "Newell_Coupling",
    title: str = "Residuals vs Newell coupling function",
) -> None:
    if coupling_col not in predictions_df.columns:
        logger.warning("plot_residual_vs_newell_coupling: '%s' missing.", coupling_col)
        return
    df = predictions_df.dropna(subset=["actual", "predicted", coupling_col]).copy()
    if df.empty:
        return
    residual = np.asarray(df["actual"]) - np.asarray(df["predicted"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(df[coupling_col], residual, alpha=0.25, s=6, color="#2b8cbe")
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1)
    # Overlay a rolling mean to show any residual trend.
    order = np.argsort(df[coupling_col].to_numpy())
    coupling_sorted = df[coupling_col].to_numpy()[order]
    residual_sorted = residual[order]
    if len(residual_sorted) > 40:
        window = max(20, len(residual_sorted) // 100)
        rolling = pd.Series(residual_sorted).rolling(window, center=True, min_periods=1).mean()
        ax.plot(coupling_sorted, rolling, color="black", linewidth=1.5, label=f"rolling mean (w={window})")
        ax.legend()
    ax.set_xlabel("Newell coupling (units: v^{4/3} B_T^{2/3} sin^{8/3}(theta/2))")
    ax.set_ylabel("Residual (actual − predicted)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


def plot_bz_southward_event_panel(
    merged_df: pd.DataFrame,
    output_path: Path,
    window_hours: int = 48,
    title: str = "Representative southward-Bz event",
) -> None:
    """Find the single largest SYM/H depression in the frame and plot
    SYM/H, Bz, Newell coupling, and OCB |MLat| around it."""
    required = {"datetime", "BZ__GSM_nT", "SYM/H_INDEX_nT", "ocb_mlat"}
    missing = required - set(merged_df.columns)
    if missing:
        logger.warning("plot_bz_southward_event_panel: missing %s", missing)
        return
    df = merged_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    df = df.sort_values("datetime")
    min_idx = df["SYM/H_INDEX_nT"].idxmin()
    if not np.isfinite(min_idx):
        return
    t_event = df.loc[min_idx, "datetime"]
    dt = pd.Timedelta(hours=window_hours)
    sub = df[(df["datetime"] >= t_event - dt) & (df["datetime"] <= t_event + dt)]
    if sub.empty:
        return

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(sub["datetime"], sub["SYM/H_INDEX_nT"], color="#d62728")
    axes[0].axhline(0, color="black", linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("SYM/H (nT)")
    axes[0].set_title(f"Event around {t_event:%Y-%m-%d %H:%M} UT")
    axes[1].plot(sub["datetime"], sub["BZ__GSM_nT"], color="#1f77b4")
    axes[1].axhline(0, color="black", linestyle=":", linewidth=0.8)
    axes[1].set_ylabel("Bz GSM (nT)")
    if "Newell_Coupling" in sub.columns:
        axes[2].plot(sub["datetime"], sub["Newell_Coupling"], color="#2ca02c")
    axes[2].set_ylabel("Newell coupling")
    axes[3].scatter(sub["datetime"], np.abs(sub["ocb_mlat"]), s=6, alpha=0.7, color="black", label="|OCB MLat|")
    axes[3].set_ylabel("|OCB MLat|")
    axes[3].set_xlabel("UT")
    axes[3].legend(loc="best")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Model comparison bar plot (SW / AR / b2i / SW+AR+b2i)
# ---------------------------------------------------------------------------


def plot_model_variant_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path,
    metric: str = "RMSE",
    title: str = "Model-variant comparison",
) -> None:
    """Grouped bar plot: rows = sectors, groups = {SW, AR, b2i, SW+AR+b2i}."""
    required = {"sector", "variant", metric}
    missing = required - set(comparison_df.columns)
    if missing:
        logger.warning("plot_model_variant_comparison: missing %s", missing)
        return
    df = comparison_df.copy()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df, x="sector", y=metric, hue="variant", ax=ax)
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.set_xlabel("Sector")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Lag-curve helper (used by AR-OCB script)
# ---------------------------------------------------------------------------


def plot_lag_curve(
    lag_df: pd.DataFrame,
    output_path: Path,
    x: str = "lag_minutes",
    y: str = "RMSE",
    hue: str = "variant",
    style: str = "sector",
    title: str = "RMSE vs autoregressive lag",
) -> None:
    df = lag_df.copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=df, x=x, y=y, hue=hue, style=style, marker="o", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Lag (minutes)")
    ax.set_ylabel(y)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Overfitting diagnostics
# ---------------------------------------------------------------------------


def plot_overfit_gap_bar(
    overfit_df: pd.DataFrame,
    output_path: Path,
    title: str = "Train vs val vs test RMSE per sector and model",
    flag_threshold: float = 0.40,
    watchlist_threshold: float = 0.25,
) -> None:
    """Grouped bar chart of train/val/test RMSE; marks overfit cases.

    Phase F: annotate both the ``watchlist`` (0.25 < gap_rel <= 0.40) and
    ``overfit`` (gap_rel > 0.40) thresholds so the plot reads at a glance.
    """
    required = {"sector", "model", "train_rmse", "val_rmse", "test_rmse"}
    missing = required - set(overfit_df.columns)
    if missing:
        logger.warning("plot_overfit_gap_bar: missing %s", missing)
        return
    df = overfit_df.copy()
    long = df.melt(
        id_vars=["sector", "model"],
        value_vars=["train_rmse", "val_rmse", "test_rmse"],
        var_name="split", value_name="rmse",
    )
    long["split"] = long["split"].str.replace("_rmse", "", regex=False)

    sectors = sorted(df["sector"].dropna().unique().tolist())
    fig, axes = plt.subplots(len(sectors), 1, figsize=(12, 3.0 * len(sectors)), sharex=True)
    if len(sectors) == 1:
        axes = [axes]
    for ax, sector in zip(axes, sectors):
        sub = long[long["sector"] == sector]
        if sub.empty:
            ax.set_visible(False)
            continue
        sns.barplot(
            data=sub, x="model", y="rmse", hue="split",
            order=sorted(sub["model"].unique()), ax=ax,
        )
        ax.set_title(sector)
        ax.set_xlabel("")
        ax.set_ylabel("RMSE (deg)")
        # Annotate overfitting flags.
        sect_rows = df[df["sector"] == sector]
        for i, model_name in enumerate(sorted(sub["model"].unique())):
            row = sect_rows[sect_rows["model"] == model_name]
            if row.empty:
                continue
            gap_rel = float(row.iloc[0].get("gap_relative", float("nan")))
            if np.isfinite(gap_rel):
                if gap_rel > flag_threshold:
                    ax.text(
                        i, ax.get_ylim()[1] * 0.95, "overfit",
                        ha="center", va="top", color="red", fontsize=9,
                    )
                elif gap_rel > watchlist_threshold:
                    ax.text(
                        i, ax.get_ylim()[1] * 0.95, "watchlist",
                        ha="center", va="top", color="orange", fontsize=9,
                    )
        ax.tick_params(axis="x", rotation=30)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Preprocessing funnel
# ---------------------------------------------------------------------------


def plot_preprocessing_funnel(
    stats_dict: Dict[str, Any],
    output_path: Path,
    title: str = "Preprocessing data flow",
) -> None:
    """Bar chart showing how rows shrink at each preprocessing stage."""
    raw = stats_dict.get("raw", {}) or {}
    after_filter = stats_dict.get("after_loader_filter", {}) or {}
    after_omni = stats_dict.get("after_omni_merge", {}) or {}
    per_sector = stats_dict.get("per_sector", {}) or {}
    splits = stats_dict.get("splits", {}) or {}

    stages = ["raw", "|MLat| filter", "OMNI causal merge"]
    sources = ["nightside", "dayside"]
    values = {
        "nightside": [
            raw.get("nightside_raw_after_b6_anchor", 0),
            after_filter.get("nightside_after_mlat_filter", 0),
            after_omni.get("nightside_after_omni_merge", 0),
        ],
        "dayside": [
            raw.get("dayside_raw_after_ocb_anchor", 0),
            after_filter.get("dayside_after_mlat_filter", 0),
            after_omni.get("dayside_after_omni_merge", 0),
        ],
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    width = 0.35
    x = np.arange(len(stages))
    for j, src in enumerate(sources):
        axes[0].bar(x + (j - 0.5) * width, values[src], width=width, label=src)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, rotation=15)
    axes[0].set_ylabel("Row count")
    axes[0].set_title("Loader -> merge")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    sector_names = list(per_sector.keys())
    final_counts = [per_sector[s].get("final", 0) for s in sector_names]
    axes[1].bar(sector_names, final_counts, color="#4C78A8")
    axes[1].set_ylabel("Final row count")
    axes[1].set_title("Per-sector final dataset size")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Multi-bin classification comparison
# ---------------------------------------------------------------------------


def plot_classification_binning_comparison(
    classification_df: pd.DataFrame,
    output_path: Path,
    metric: str = "BalancedAccuracy",
    title: Optional[str] = None,
) -> None:
    """Bar chart comparing best model per scheme {binary, 4-bin, 10-bin} per sector."""
    required = {"sector", "target", "model", metric}
    missing = required - set(classification_df.columns)
    if missing:
        logger.warning("plot_classification_binning_comparison: missing %s", missing)
        return
    df = classification_df.copy()
    df = df[df["target"].isin(["binary", "4-bin", "10-bin"])]
    df = df.dropna(subset=[metric])
    if df.empty:
        return
    best = df.sort_values(metric, ascending=False).groupby(["sector", "target"], as_index=False).first()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=best, x="sector", y=metric, hue="target",
                hue_order=["binary", "4-bin", "10-bin"], ax=ax)
    ax.set_title(title or f"Best {metric} per sector \u00d7 binning scheme")
    ax.set_ylabel(metric)
    ax.set_xlabel("Sector")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. Storm-class mix by split
# ---------------------------------------------------------------------------


def plot_storm_mix_by_split(
    sector_frames: Dict[str, pd.DataFrame],
    output_path: Path,
    sym_h_col: str = "SYM/H_INDEX_nT",
    time_col: str = "datetime",
    split_config=None,
    title: str = "Storm-class distribution per train/val/test split",
) -> None:
    """Stacked-bar of {quiet, moderate, strong} fraction per sector/split.

    Answers: "is the test set over-representing quiet conditions?" — if the
    strong-storm fraction tracks cleanly across train/val/test, the temporal
    split is honest. Otherwise the thesis should call out the mix.
    """
    if split_config is None:
        from ocb.data.splits import default_temporal_split_config
        split_config = default_temporal_split_config()
    buckets = default_storm_buckets()
    rows: List[Dict[str, Any]] = []
    for sector, df in sector_frames.items():
        if df is None or df.empty or sym_h_col not in df.columns or time_col not in df.columns:
            continue
        ts = pd.to_datetime(df[time_col], format="mixed")
        classes = classify_storm(df[sym_h_col], buckets)
        df_split = pd.DataFrame({"time": ts, "class": classes.values})
        masks = {
            "train": (df_split["time"] >= split_config.train_start) & (df_split["time"] <= split_config.train_end),
            "val": (df_split["time"] >= split_config.val_start) & (df_split["time"] <= split_config.val_end),
            "test": (df_split["time"] >= split_config.test_start) & (df_split["time"] <= split_config.test_end),
        }
        for split_name, mask in masks.items():
            sub = df_split.loc[mask]
            if sub.empty:
                continue
            total = float(len(sub))
            counts = sub["class"].value_counts(normalize=True)
            for cls in ("quiet", "moderate", "strong"):
                rows.append({
                    "sector": sector,
                    "split": split_name,
                    "storm_class": cls,
                    "fraction": float(counts.get(cls, 0.0)),
                    "n": int(sub["class"].eq(cls).sum()),
                    "total": int(total),
                })
    if not rows:
        logger.warning("plot_storm_mix_by_split: no usable rows.")
        return
    df_long = pd.DataFrame(rows)
    sectors = sorted(df_long["sector"].unique().tolist())
    fig, axes = plt.subplots(1, len(sectors), figsize=(2.6 * len(sectors) + 1.5, 4), sharey=True)
    if len(sectors) == 1:
        axes = [axes]
    palette = {"quiet": "#7fb069", "moderate": "#f9c846", "strong": "#e94f37"}
    for ax, sector in zip(axes, sectors):
        sub = df_long[df_long["sector"] == sector]
        pivot = sub.pivot(index="split", columns="storm_class", values="fraction").fillna(0.0)
        pivot = pivot.reindex(index=["train", "val", "test"]).fillna(0.0)
        pivot = pivot.reindex(columns=["quiet", "moderate", "strong"]).fillna(0.0)
        bottoms = np.zeros(len(pivot))
        x = np.arange(len(pivot))
        for cls in ("quiet", "moderate", "strong"):
            vals = pivot[cls].values
            ax.bar(x, vals, bottom=bottoms, color=palette[cls], label=cls)
            bottoms = bottoms + vals
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index)
        ax.set_title(sector, fontsize=9)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Fraction of rows")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)
    df_long.to_csv(Path(output_path).with_suffix(".csv"), index=False)
