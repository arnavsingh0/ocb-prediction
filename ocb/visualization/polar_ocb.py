"""Continuous polar OCB boundary plots, geographic maps, and approach comparison.

Three approaches, one figure per hemisphere x storm severity:

1. ``global``   – use the per-hemisphere ``global_{north,south}`` regressor.
2. ``stitched`` – use the dayside model on MLT in (6, 18) and the nightside
                  model on the rest. Boundaries from the two halves are
                  joined into a single curve per hemisphere.
3. ``quantile`` – use the per-hemisphere quantile regressor (predicts
                  p10/p50/p90 directly per row), then bin by MLT.

For all three, predictions are bucketed into MLT bins so the resulting
boundary curve is genuinely continuous in MLT. Performance per
``(approach, hemisphere, storm_bucket)`` is written to
``outputs/results/polar_approach_comparison_{sector}.csv`` shards.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ocb.evaluation.metrics import regression_metrics
from ocb.visualization.figures import save_current_figure
from ocb.visualization.thesis_plots import classify_storm, default_storm_buckets

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data assembly helpers
# ---------------------------------------------------------------------------


def _load_test_drivers(base_dir: Path, sector: str) -> Optional[pd.DataFrame]:
    """Return ``(datetime, ocb_mlt, ocb_mlat, SYM/H_INDEX_nT, ...)`` for a sector."""
    path = base_dir / "data" / "processed" / f"test_{sector}.csv"
    if not path.exists():
        logger.warning("Missing processed test split: %s", path)
        return None
    cols = ["datetime", "ocb_mlat", "ocb_mlt", "is_northern_hemisphere"]
    extras = ["SYM/H_INDEX_nT", "Newell_Coupling", "BZ__GSM_nT", "FLOW_PRESSURE_nPa", "FLOW_SPEED__GSE_km/s"]
    head = pd.read_csv(path, nrows=1)
    keep = cols + [c for c in extras if c in head.columns]
    df = pd.read_csv(path, usecols=keep)
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    return df


def _load_predictions(base_dir: Path, sector: str, model: str) -> Optional[pd.DataFrame]:
    path = base_dir / "outputs" / "results" / f"regression_predictions_{sector}_{model}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    return df


def _load_quantile_predictions(base_dir: Path, sector: str) -> Optional[pd.DataFrame]:
    path = base_dir / "outputs" / "results" / f"quantile_predictions_{sector}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    return df


def _best_regression_model(
    base_dir: Path, sector: str,
    metric: str = "RMSE", lower_is_better: bool = True,
) -> Optional[str]:
    perf_path = base_dir / "outputs" / "results" / "regression_performance_table.csv"
    if not perf_path.exists():
        return None
    perf = pd.read_csv(perf_path)
    if "sector" not in perf.columns or "model" not in perf.columns or metric not in perf.columns:
        return None
    sub = perf[perf["sector"] == sector].dropna(subset=[metric])
    excluded = {"Persistence", "Climatology"}
    sub = sub[~sub["model"].isin(excluded)]
    if sub.empty:
        return None
    sub = sub.sort_values(metric, ascending=lower_is_better)
    return str(sub.iloc[0]["model"])


def attach_drivers(
    pred_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    cols: Sequence[str] = ("ocb_mlt", "SYM/H_INDEX_nT", "is_northern_hemisphere"),
) -> pd.DataFrame:
    """Attach driver columns from ``drivers_df`` to ``pred_df`` by datetime."""
    join_cols = ["datetime"] + [c for c in cols if c in drivers_df.columns]
    merged = pred_df.merge(drivers_df[join_cols], on="datetime", how="left")
    return merged


# ---------------------------------------------------------------------------
# Per-approach prediction frames
# ---------------------------------------------------------------------------


def build_global_prediction_frame(
    base_dir: Path, hemisphere: str, model: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    sector = f"global_{hemisphere}"
    if model is None:
        model = _best_regression_model(base_dir, sector)
    if model is None:
        return None
    drivers = _load_test_drivers(base_dir, sector)
    preds = _load_predictions(base_dir, sector, model)
    if drivers is None or preds is None:
        return None
    out = attach_drivers(preds, drivers)
    out["approach"] = "global"
    out["sector"] = sector
    out["source_model"] = model
    return out


def build_stitched_prediction_frame(
    base_dir: Path, hemisphere: str,
    day_model: Optional[str] = None, night_model: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    day_sector = f"dayside_{hemisphere}"
    night_sector = f"nightside_{hemisphere}"
    day_model = day_model or _best_regression_model(base_dir, day_sector)
    night_model = night_model or _best_regression_model(base_dir, night_sector)
    if day_model is None or night_model is None:
        return None
    day_drivers = _load_test_drivers(base_dir, day_sector)
    night_drivers = _load_test_drivers(base_dir, night_sector)
    day_pred = _load_predictions(base_dir, day_sector, day_model)
    night_pred = _load_predictions(base_dir, night_sector, night_model)
    if day_drivers is None or day_pred is None or night_drivers is None or night_pred is None:
        return None
    day = attach_drivers(day_pred, day_drivers)
    day["approach"] = "stitched"
    day["sector"] = day_sector
    day["source_model"] = day_model
    night = attach_drivers(night_pred, night_drivers)
    night["approach"] = "stitched"
    night["sector"] = night_sector
    night["source_model"] = night_model
    return pd.concat([day, night], ignore_index=True)


def build_quantile_prediction_frame(
    base_dir: Path, hemisphere: str,
) -> Optional[pd.DataFrame]:
    sector = f"global_{hemisphere}"
    drivers = _load_test_drivers(base_dir, sector)
    qpred = _load_quantile_predictions(base_dir, sector)
    if drivers is None or qpred is None:
        return None
    out = attach_drivers(qpred, drivers)
    out["approach"] = "quantile"
    out["sector"] = sector
    out["source_model"] = "Quantile"
    return out


# ---------------------------------------------------------------------------
# MLT binning + storm classification
# ---------------------------------------------------------------------------


def bin_predictions_by_mlt(
    df: pd.DataFrame,
    storm_buckets: Optional[Dict[str, Tuple[float, float]]] = None,
    sym_h_col: str = "SYM/H_INDEX_nT",
    n_bins: int = 48,
    quantile_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Median actual/predicted |MLat| per MLT bin × storm bucket."""
    if "ocb_mlt" not in df.columns:
        return pd.DataFrame()
    buckets = storm_buckets or default_storm_buckets()
    work = df.dropna(subset=["ocb_mlt", "predicted", "actual"]).copy()
    if work.empty:
        return pd.DataFrame()
    if sym_h_col in work.columns:
        work["storm_class"] = classify_storm(work[sym_h_col], buckets)
    else:
        work["storm_class"] = "all"
    work["abs_actual"] = work["actual"].abs()
    work["abs_pred"] = work["predicted"].abs()
    edges = np.linspace(0.0, 24.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    work["mlt_bin"] = pd.cut(work["ocb_mlt"].clip(0, 24), bins=edges, labels=centers, include_lowest=True)
    grouped = (
        work.groupby(["storm_class", "mlt_bin"], observed=True)
        .agg(
            actual_p50=("abs_actual", "median"),
            actual_p10=("abs_actual", lambda s: float(np.nanpercentile(s, 10)) if len(s) else np.nan),
            actual_p90=("abs_actual", lambda s: float(np.nanpercentile(s, 90)) if len(s) else np.nan),
            predicted_median=("abs_pred", "median"),
            n=("abs_pred", "count"),
        )
        .reset_index()
    )
    if quantile_cols:
        for col in quantile_cols:
            if col not in work.columns:
                continue
            work[f"abs_{col}"] = work[col].abs()
            agg = (
                work.groupby(["storm_class", "mlt_bin"], observed=True)[f"abs_{col}"]
                .median()
                .reset_index()
                .rename(columns={f"abs_{col}": f"predicted_{col}"})
            )
            grouped = grouped.merge(agg, on=["storm_class", "mlt_bin"], how="left")
    # Always expose predicted_p50: prefer the quantile p50 if present, else the
    # median of the deterministic point predictions.
    if "predicted_p50" not in grouped.columns:
        grouped["predicted_p50"] = grouped["predicted_median"]
    grouped["mlt_bin"] = grouped["mlt_bin"].astype(float)
    return grouped


def compute_approach_performance(
    df: pd.DataFrame,
    storm_buckets: Optional[Dict[str, Tuple[float, float]]] = None,
    sym_h_col: str = "SYM/H_INDEX_nT",
) -> pd.DataFrame:
    """Per-row test RMSE/MAE by storm bucket for a single approach DataFrame."""
    if df.empty:
        return pd.DataFrame()
    buckets = storm_buckets or default_storm_buckets()
    work = df.dropna(subset=["actual", "predicted"]).copy()
    if sym_h_col in work.columns:
        work["storm_class"] = classify_storm(work[sym_h_col], buckets)
    else:
        work["storm_class"] = "all"
    rows: List[Dict[str, object]] = []
    sectors = work["sector"].unique() if "sector" in work.columns else [""]
    approach = work["approach"].iloc[0] if "approach" in work.columns else "unknown"
    for storm in list(buckets.keys()) + ["all"]:
        if storm == "all":
            sub = work
        else:
            sub = work[work["storm_class"] == storm]
        if sub.empty:
            continue
        m = regression_metrics(sub["actual"].abs().to_numpy(), sub["predicted"].abs().to_numpy())
        rows.append({
            "approach": approach,
            "sector_group": ",".join(sorted(map(str, sectors))),
            "storm_class": storm,
            "n": int(len(sub)),
            **m,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


_APPROACH_STYLES: Dict[str, Dict[str, object]] = {
    "global": {"color": "#1f77b4", "linestyle": "-", "label": "Global model"},
    "stitched": {"color": "#2ca02c", "linestyle": "--", "label": "Stitched day+night"},
    "quantile": {"color": "#d62728", "linestyle": "-.", "label": "Quantile p50"},
}


def _polar_setup(ax) -> None:
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.linspace(0, 2 * np.pi, 12, endpoint=False))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
    ax.grid(True, alpha=0.3)


def _r_from_mlat(abs_mlat: np.ndarray, mlat_max: float = 90.0) -> np.ndarray:
    return mlat_max - np.asarray(abs_mlat, dtype=float)


def plot_continuous_polar_ocb(
    binned_frames: Dict[str, pd.DataFrame],
    output_path: Path,
    storm_class: str,
    hemisphere: str,
    quantile_frame: Optional[pd.DataFrame] = None,
    mlat_min: float = 60.0,
    mlat_max: float = 90.0,
    title: Optional[str] = None,
) -> None:
    """One polar panel per hemisphere combining the available approaches."""
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")
    _polar_setup(ax)
    ax.set_ylim(0, mlat_max - mlat_min)
    rticks = [_r_from_mlat(np.array([60.0])).item(),
              _r_from_mlat(np.array([70.0])).item(),
              _r_from_mlat(np.array([80.0])).item()]
    ax.set_rticks([t for t in rticks if 0 <= t <= mlat_max - mlat_min])
    ax.set_yticklabels(["60\u00b0", "70\u00b0", "80\u00b0"])

    plotted_observed = False
    for approach, df in binned_frames.items():
        if df is None or df.empty:
            continue
        sub = df[df["storm_class"] == storm_class].dropna(subset=["mlt_bin"]).sort_values("mlt_bin")
        if sub.empty:
            continue
        theta = (sub["mlt_bin"].astype(float).to_numpy() / 24.0) * 2.0 * np.pi
        if not plotted_observed:
            r_obs = _r_from_mlat(sub["actual_p50"].to_numpy(), mlat_max)
            ax.plot(theta, r_obs, color="black", linewidth=2.5, label="Observed (median)")
            ax.fill_between(
                theta,
                _r_from_mlat(sub["actual_p10"].to_numpy(), mlat_max),
                _r_from_mlat(sub["actual_p90"].to_numpy(), mlat_max),
                color="black", alpha=0.10, label="Observed p10–p90",
            )
            plotted_observed = True
        style = _APPROACH_STYLES.get(approach, {"color": "gray", "linestyle": ":", "label": approach})
        r_pred = _r_from_mlat(sub["predicted_p50"].to_numpy(), mlat_max)
        ax.plot(theta, r_pred, color=style["color"], linestyle=style["linestyle"],
                linewidth=2.0, label=style["label"])

    if quantile_frame is not None and not quantile_frame.empty:
        sub = quantile_frame[quantile_frame["storm_class"] == storm_class].dropna(subset=["mlt_bin"]).sort_values("mlt_bin")
        if not sub.empty and "predicted_p10" in sub.columns and "predicted_p90" in sub.columns:
            theta = (sub["mlt_bin"].astype(float).to_numpy() / 24.0) * 2.0 * np.pi
            r_lo = _r_from_mlat(sub["predicted_p10"].to_numpy(), mlat_max)
            r_hi = _r_from_mlat(sub["predicted_p90"].to_numpy(), mlat_max)
            ax.fill_between(theta, r_lo, r_hi, color="#d62728", alpha=0.15,
                            label="Quantile p10–p90")

    ax.set_title(
        title or f"Continuous OCB boundary — {hemisphere.title()}, {storm_class.title()} storm",
        pad=20,
    )
    ax.legend(loc="lower left", bbox_to_anchor=(-0.15, -0.12), fontsize=9, ncol=2)
    save_current_figure(output_path)
    plt.close(fig)


def plot_polar_severity_grid(
    binned_frames: Dict[str, pd.DataFrame],
    output_path: Path,
    hemisphere: str,
    storms: Sequence[str] = ("quiet", "moderate", "strong"),
    quantile_frame: Optional[pd.DataFrame] = None,
    mlat_min: float = 60.0,
    mlat_max: float = 90.0,
) -> None:
    """3 storm levels × 3 approaches grid, one figure per hemisphere."""
    approaches = [a for a in ("global", "stitched", "quantile") if binned_frames.get(a) is not None
                  and not binned_frames[a].empty]
    if not approaches:
        logger.warning("plot_polar_severity_grid: no approaches with data; skipping.")
        return
    fig, axes = plt.subplots(
        len(storms), len(approaches),
        figsize=(5.0 * len(approaches), 5.0 * len(storms)),
        subplot_kw=dict(projection="polar"),
        squeeze=False,
    )
    for i, storm in enumerate(storms):
        for j, approach in enumerate(approaches):
            ax = axes[i][j]
            _polar_setup(ax)
            ax.set_ylim(0, mlat_max - mlat_min)
            df = binned_frames[approach]
            sub = df[df["storm_class"] == storm].dropna(subset=["mlt_bin"]).sort_values("mlt_bin")
            if sub.empty:
                ax.set_title(f"{approach}\n{storm}\n(no data)", fontsize=9)
                continue
            theta = (sub["mlt_bin"].astype(float).to_numpy() / 24.0) * 2.0 * np.pi
            r_obs = _r_from_mlat(sub["actual_p50"].to_numpy(), mlat_max)
            r_pred = _r_from_mlat(sub["predicted_p50"].to_numpy(), mlat_max)
            ax.plot(theta, r_obs, color="black", linewidth=1.8, label="Observed")
            style = _APPROACH_STYLES.get(approach, {})
            ax.plot(theta, r_pred, color=style.get("color", "tab:blue"),
                    linestyle=style.get("linestyle", "-"), linewidth=1.8, label="Predicted")
            if approach == "quantile" and quantile_frame is not None:
                qsub = quantile_frame[quantile_frame["storm_class"] == storm].dropna(subset=["mlt_bin"]).sort_values("mlt_bin")
                if not qsub.empty and "predicted_p10" in qsub.columns:
                    qtheta = (qsub["mlt_bin"].astype(float).to_numpy() / 24.0) * 2.0 * np.pi
                    ax.fill_between(
                        qtheta,
                        _r_from_mlat(qsub["predicted_p10"].to_numpy(), mlat_max),
                        _r_from_mlat(qsub["predicted_p90"].to_numpy(), mlat_max),
                        color="#d62728", alpha=0.15,
                    )
            if i == 0:
                ax.set_title(f"{approach.title()}", pad=18, fontsize=11)
            if j == 0:
                ax.text(-0.32, 0.5, storm.title(), transform=ax.transAxes,
                        rotation=90, va="center", ha="right", fontsize=12, fontweight="bold")
    fig.suptitle(f"OCB boundary by storm severity × approach — {hemisphere.title()} hemisphere",
                 fontsize=14)
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


def render_all_polar_plots(
    base_dir: Path,
    output_dir: Path,
    hemispheres: Sequence[str] = ("north", "south"),
    storms: Sequence[str] = ("quiet", "moderate", "strong"),
    storm_buckets: Optional[Dict[str, Tuple[float, float]]] = None,
) -> pd.DataFrame:
    """Build all per-hemisphere polar figures + a comparison performance frame."""
    output_dir.mkdir(parents=True, exist_ok=True)
    buckets = storm_buckets or default_storm_buckets()
    perf_rows: List[pd.DataFrame] = []
    for hemi in hemispheres:
        binned: Dict[str, pd.DataFrame] = {}
        quantile_binned: Optional[pd.DataFrame] = None
        for approach, builder in (
            ("global", lambda h=hemi: build_global_prediction_frame(base_dir, h)),
            ("stitched", lambda h=hemi: build_stitched_prediction_frame(base_dir, h)),
            ("quantile", lambda h=hemi: build_quantile_prediction_frame(base_dir, h)),
        ):
            df = builder()
            if df is None or df.empty:
                logger.info("No data for approach %s / %s", approach, hemi)
                continue
            quant_cols = [c for c in ("p10", "p50", "p90") if c in df.columns]
            binned_df = bin_predictions_by_mlt(df, storm_buckets=buckets,
                                               quantile_cols=quant_cols if approach == "quantile" else None)
            binned[approach] = binned_df
            if approach == "quantile":
                quantile_binned = binned_df
            perf_rows.append(compute_approach_performance(df, storm_buckets=buckets))

        for storm in storms:
            plot_continuous_polar_ocb(
                binned, output_dir / f"polar_ocb_continuous_{hemi}_{storm}.png",
                storm_class=storm, hemisphere=hemi, quantile_frame=quantile_binned,
            )
        plot_polar_severity_grid(
            binned, output_dir / f"polar_ocb_severity_grid_{hemi}.png",
            hemisphere=hemi, storms=storms, quantile_frame=quantile_binned,
        )

    perf = pd.concat([p for p in perf_rows if p is not None and not p.empty], ignore_index=True) \
        if perf_rows else pd.DataFrame()
    return perf


# ---------------------------------------------------------------------------
# Geographic maps (uses aacgmv2 for AACGM-v2 -> geographic conversion)
# ---------------------------------------------------------------------------


def _representative_date_for_storm(
    df: pd.DataFrame,
    storm_class: str,
    sym_h_col: str = "SYM/H_INDEX_nT",
    storm_buckets: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Optional[pd.Timestamp]:
    """Median datetime of test rows in the requested storm bucket."""
    buckets = storm_buckets or default_storm_buckets()
    work = df.dropna(subset=["datetime"]).copy()
    if sym_h_col in work.columns:
        work["storm_class"] = classify_storm(work[sym_h_col], buckets)
        work = work[work["storm_class"] == storm_class]
    if work.empty:
        return None
    work["datetime"] = pd.to_datetime(work["datetime"], format="mixed")
    return work["datetime"].quantile(0.5)


def _mlt_to_mlon_at_ut(target_mlts: np.ndarray, ut: pd.Timestamp) -> np.ndarray:
    """Invert ``convert_mlt`` at a fixed UT by sampling on a 1-deg mlon grid."""
    try:
        import aacgmv2
    except Exception:  # noqa: BLE001
        logger.warning("aacgmv2 unavailable; geographic conversion skipped.")
        return np.full_like(target_mlts, np.nan, dtype=float)
    grid_mlon = np.arange(-180.0, 180.0, 1.0)
    grid_mlt = np.asarray(aacgmv2.convert_mlt(grid_mlon, ut.to_pydatetime(), m2a=False))
    # Wrap MLT grid to [0, 24) and unwrap for interpolation.
    grid_mlt = np.mod(grid_mlt, 24.0)
    order = np.argsort(grid_mlt)
    sg_mlt = grid_mlt[order]
    sg_mlon = grid_mlon[order]
    return np.interp(np.mod(np.asarray(target_mlts), 24.0), sg_mlt, sg_mlon)


def _aacgm_mag_to_geo(
    mlats: np.ndarray, mlons: np.ndarray, ut: pd.Timestamp,
    altitude_km: float = 110.0,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import aacgmv2
    except Exception:  # noqa: BLE001
        n = len(mlats)
        return np.full(n, np.nan), np.full(n, np.nan)
    glats, glons, _ = aacgmv2.convert_latlon_arr(
        np.asarray(mlats, dtype=float),
        np.asarray(mlons, dtype=float),
        float(altitude_km),
        ut.to_pydatetime(),
        method_code="A2G",
    )
    return np.asarray(glats), np.asarray(glons)


def _build_geo_boundary(
    binned_df: pd.DataFrame,
    storm_class: str,
    representative_ut: pd.Timestamp,
    hemisphere: str,
    column: str = "predicted_p50",
) -> Optional[pd.DataFrame]:
    sub = binned_df[binned_df["storm_class"] == storm_class].dropna(subset=["mlt_bin", column]).sort_values("mlt_bin")
    if sub.empty:
        return None
    mlts = sub["mlt_bin"].astype(float).to_numpy()
    abs_mlats = sub[column].astype(float).to_numpy()
    sign = 1.0 if hemisphere == "north" else -1.0
    mlats = sign * abs_mlats
    mlons = _mlt_to_mlon_at_ut(mlts, representative_ut)
    glats, glons = _aacgm_mag_to_geo(mlats, mlons, representative_ut)
    return pd.DataFrame({
        "mlt": mlts,
        "abs_mag_lat": abs_mlats,
        "mag_lat": mlats,
        "mag_lon": mlons,
        "geo_lat": glats,
        "geo_lon": glons,
    })


_STORM_LINE_STYLES: Dict[str, Dict[str, object]] = {
    "quiet":    {"linestyle": "-",  "color": "#c4112f", "label": "Quiet"},
    "moderate": {"linestyle": "--", "color": "#c4112f", "label": "Moderate"},
    "strong":   {"linestyle": ":",  "color": "#c4112f", "label": "Severe"},
}


def _segment_by_longitude_jumps(
    lons: np.ndarray, lats: np.ndarray, threshold_deg: float = 90.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split a polyline at large longitude jumps so plot doesn't draw a line
    across the whole map when the boundary wraps from +180 → -180."""
    if len(lons) < 2:
        return [(lons, lats)] if len(lons) else []
    diffs = np.abs(np.diff(lons))
    breaks = np.where(diffs > threshold_deg)[0]
    if breaks.size == 0:
        return [(lons, lats)]
    segments: List[Tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for b in breaks:
        segments.append((lons[start : b + 1], lats[start : b + 1]))
        start = b + 1
    segments.append((lons[start:], lats[start:]))
    return [(lo, la) for lo, la in segments if len(lo) >= 2]


def _build_geo_boundary_ut_average(
    binned_df: pd.DataFrame,
    storm_class: str,
    representative_ut: pd.Timestamp,
    hemisphere: str,
    column: str = "predicted_p50",
    n_uts: int = 24,
) -> Optional[pd.DataFrame]:
    """Average geographic boundary over a full UT day for stability.

    For each MLT bin we compute the magnetic boundary, then sweep UT in
    ``n_uts`` evenly spaced steps over the day of ``representative_ut``,
    converting MLT->mlon and mag->geo at each UT. The average geographic
    latitude per longitude bin gives the climatological geographic boundary
    for that storm class.
    """
    sub = (binned_df[binned_df["storm_class"] == storm_class]
           .dropna(subset=["mlt_bin", column])
           .sort_values("mlt_bin"))
    if sub.empty:
        return None
    mlts = sub["mlt_bin"].astype(float).to_numpy()
    abs_mlats = sub[column].astype(float).to_numpy()
    sign = 1.0 if hemisphere == "north" else -1.0
    mlats = sign * abs_mlats
    base_day = pd.Timestamp(representative_ut).normalize()
    glat_acc: List[np.ndarray] = []
    glon_acc: List[np.ndarray] = []
    for h in np.linspace(0, 24, n_uts, endpoint=False):
        ut = base_day + pd.Timedelta(hours=float(h))
        mlons = _mlt_to_mlon_at_ut(mlts, ut)
        glats, glons = _aacgm_mag_to_geo(mlats, mlons, ut)
        if np.all(np.isnan(glats)):
            continue
        glat_acc.append(glats)
        glon_acc.append(glons)
    if not glat_acc:
        return None
    glat_arr = np.vstack(glat_acc)
    glon_arr = np.vstack(glon_acc)
    bin_edges = np.arange(-180.0, 181.0, 5.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    mean_lat = np.full(bin_centers.shape, np.nan)
    flat_lon = glon_arr.ravel()
    flat_lat = glat_arr.ravel()
    valid = np.isfinite(flat_lon) & np.isfinite(flat_lat)
    if not valid.any():
        return None
    bin_idx = np.digitize(flat_lon[valid], bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, len(bin_centers) - 1)
    for k in range(len(bin_centers)):
        mask = bin_idx == k
        if mask.any():
            mean_lat[k] = float(np.nanmean(flat_lat[valid][mask]))
    return pd.DataFrame({"geo_lon": bin_centers, "geo_lat": mean_lat}).dropna()


def plot_continuous_geo_ocb(
    binned_frames: Dict[str, pd.DataFrame],
    drivers_per_hemi: Dict[str, pd.DataFrame],
    output_path: Path,
    hemisphere: str,
    storms: Sequence[str] = ("quiet", "moderate", "strong"),
    uts: Sequence[str] = ("ut_average",),
    storm_buckets: Optional[Dict[str, Tuple[float, float]]] = None,
    reference_mlat: float = 73.0,
    approach: str = "global",
) -> None:
    """Mercator world map of the continuous OCB by storm severity.

    Renders one figure per hemisphere with three OCB curves (quiet / moderate
    / severe), a reference magnetic-latitude circle, coastlines, and a pole
    marker — matching the example reference style provided by the user.

    ``approach`` selects which prediction frame in ``binned_frames`` supplies
    the boundary (default ``global``). ``uts`` may include the special token
    ``"ut_average"`` to UT-average the geographic boundary, otherwise each
    entry must be ``"HH:MM"``.
    """
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except Exception as exc:  # noqa: BLE001
        logger.warning("plot_continuous_geo_ocb: cartopy unavailable (%s); skipping.", exc)
        return

    drivers = drivers_per_hemi.get(hemisphere)
    if drivers is None or drivers.empty:
        logger.warning("plot_continuous_geo_ocb: no drivers for %s", hemisphere)
        return

    src = binned_frames.get(approach)
    if src is None or src.empty:
        logger.warning("plot_continuous_geo_ocb: missing prediction frame for approach=%s", approach)
        return

    n_panels = len(uts)
    fig, axes = plt.subplots(
        n_panels, 1,
        figsize=(11.0, 5.5 * n_panels),
        subplot_kw=dict(projection=ccrs.PlateCarree()),
        squeeze=False,
    )
    sign = 1.0 if hemisphere == "north" else -1.0
    pole_lat = sign * 90.0

    for j, ut_token in enumerate(uts):
        ax = axes[j][0]
        ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor="#c8b48a", alpha=0.85, zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#9bc7d5", alpha=0.6, zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#3a3a3a", zorder=1)
        gl = ax.gridlines(draw_labels=True, linewidth=0.4,
                          color="#2f6e8f", alpha=0.35, linestyle="-")
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 7}
        gl.ylabel_style = {"size": 7}

        for storm in storms:
            rep_date = _representative_date_for_storm(
                drivers, storm, storm_buckets=storm_buckets,
            )
            if rep_date is None:
                continue
            if str(ut_token).lower() == "ut_average":
                geo = _build_geo_boundary_ut_average(
                    src, storm, pd.Timestamp(rep_date), hemisphere,
                )
            else:
                hh, mm = (int(x) for x in str(ut_token).split(":"))
                anchor = pd.Timestamp(rep_date).normalize().replace(hour=hh, minute=mm)
                geo = _build_geo_boundary(src, storm, anchor, hemisphere)
                if geo is not None and not geo.empty:
                    geo = geo.dropna(subset=["geo_lat", "geo_lon"]).sort_values("geo_lon")
            if geo is None or geo.empty:
                continue
            style = _STORM_LINE_STYLES.get(storm, {"linestyle": "-", "color": "k",
                                                    "label": storm.title()})
            lons = geo["geo_lon"].to_numpy()
            lats = geo["geo_lat"].to_numpy()
            for seg_lons, seg_lats in _segment_by_longitude_jumps(lons, lats):
                ax.plot(seg_lons, seg_lats,
                        linestyle=style["linestyle"], color=style["color"],
                        linewidth=2.0, transform=ccrs.PlateCarree(),
                        label=style["label"] if (seg_lons is lons or seg_lons[0] == lons[0]) else None)

        # Reference magnetic latitude circle (≈ same construction as boundary, fixed mlat).
        rep_quiet_date = _representative_date_for_storm(drivers, "quiet",
                                                        storm_buckets=storm_buckets)
        if rep_quiet_date is not None:
            ref_mlts = np.linspace(0.0, 24.0, 144, endpoint=False)
            ref_mlats = np.full_like(ref_mlts, sign * reference_mlat)
            base_day = pd.Timestamp(rep_quiet_date).normalize()
            ref_glats: List[float] = []
            ref_glons: List[float] = []
            for h in np.linspace(0, 24, 24, endpoint=False):
                ut_h = base_day + pd.Timedelta(hours=float(h))
                rmlons = _mlt_to_mlon_at_ut(ref_mlts, ut_h)
                rglat, rglon = _aacgm_mag_to_geo(ref_mlats, rmlons, ut_h)
                ref_glats.extend(rglat.tolist())
                ref_glons.extend(rglon.tolist())
            ref_df = pd.DataFrame({"glat": ref_glats, "glon": ref_glons}).dropna()
            if not ref_df.empty:
                bin_edges = np.arange(-180.0, 181.0, 5.0)
                bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                idx = np.clip(np.digitize(ref_df["glon"].to_numpy(), bin_edges) - 1,
                              0, len(bin_centers) - 1)
                mean_lat = np.full(bin_centers.shape, np.nan)
                for k in range(len(bin_centers)):
                    mask = idx == k
                    if mask.any():
                        mean_lat[k] = float(np.nanmean(ref_df["glat"].to_numpy()[mask]))
                valid = np.isfinite(mean_lat)
                if valid.any():
                    for sl, la in _segment_by_longitude_jumps(bin_centers[valid], mean_lat[valid]):
                        ax.plot(sl, la, linestyle=":", color="#1f4f6e",
                                linewidth=1.2, transform=ccrs.PlateCarree(),
                                label=f"{reference_mlat:.1f} MLat" if (sl[0] == bin_centers[valid][0]) else None)

        ax.plot([0], [pole_lat], marker="o", color="black", markerfacecolor="white",
                markersize=7, transform=ccrs.PlateCarree(), label="Pole",
                linestyle="None", zorder=4)

        # Deduplicate legend entries.
        handles, labels = ax.get_legend_handles_labels()
        seen: Dict[str, object] = {}
        for h, l in zip(handles, labels):
            if l and l not in seen:
                seen[l] = h
        ax.legend(seen.values(), seen.keys(),
                  loc="lower center", bbox_to_anchor=(0.5, -0.18),
                  ncol=len(seen), fontsize=8, frameon=False)
        title_ut = "UT-averaged" if str(ut_token).lower() == "ut_average" else f"UT {ut_token}"
        ax.set_title(
            f"Continuous OCB — {hemisphere.title()} hemisphere ({title_ut}, {approach} model)",
            fontsize=11,
        )

    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


def render_all_geographic_plots(
    base_dir: Path,
    output_dir: Path,
    hemispheres: Sequence[str] = ("north", "south"),
    storms: Sequence[str] = ("quiet", "moderate", "strong"),
    uts: Sequence[str] = ("ut_average",),
    storm_buckets: Optional[Dict[str, Tuple[float, float]]] = None,
    approaches: Sequence[str] = ("global",),
    reference_mlat: float = 73.0,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    buckets = storm_buckets or default_storm_buckets()
    for hemi in hemispheres:
        binned: Dict[str, pd.DataFrame] = {}
        drivers_assembled: List[pd.DataFrame] = []
        for approach, builder in (
            ("global", lambda h=hemi: build_global_prediction_frame(base_dir, h)),
            ("stitched", lambda h=hemi: build_stitched_prediction_frame(base_dir, h)),
            ("quantile", lambda h=hemi: build_quantile_prediction_frame(base_dir, h)),
        ):
            df = builder()
            if df is None or df.empty:
                continue
            quant_cols = [c for c in ("p10", "p50", "p90") if c in df.columns]
            binned[approach] = bin_predictions_by_mlt(
                df, storm_buckets=buckets,
                quantile_cols=quant_cols if approach == "quantile" else None,
            )
            drivers_assembled.append(df)
        drivers = pd.concat(drivers_assembled, ignore_index=True) if drivers_assembled else pd.DataFrame()
        if drivers.empty:
            continue
        for approach in approaches:
            if approach not in binned:
                continue
            plot_continuous_geo_ocb(
                binned, {hemi: drivers},
                output_dir / f"polar_ocb_geographic_{hemi}_{approach}.png",
                hemisphere=hemi, storms=storms, uts=uts,
                storm_buckets=buckets, approach=approach,
                reference_mlat=reference_mlat,
            )
