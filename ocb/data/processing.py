"""Data processing: merging, feature engineering, and dataset construction."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from ocb.data.loading import (
    DEFAULT_MAX_ABS_MLAT,
    DEFAULT_MIN_ABS_MLAT,
    load_dayside_ocb,
    load_nightside_ocb,
    load_omni_data,
)
from ocb.data.splits import apply_temporal_split, default_temporal_split_config

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingStats:
    """Tracks row counts at each preprocessing stage so the user can see how
    much data was thrown away and why."""

    config: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, int] = field(default_factory=dict)
    after_loader_filter: Dict[str, int] = field(default_factory=dict)
    after_omni_merge: Dict[str, int] = field(default_factory=dict)
    per_sector: Dict[str, Dict[str, int]] = field(default_factory=dict)
    splits: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config,
            "raw": self.raw,
            "after_loader_filter": self.after_loader_filter,
            "after_omni_merge": self.after_omni_merge,
            "per_sector": self.per_sector,
            "splits": self.splits,
        }

    def to_markdown(self) -> str:
        cfg = self.config or {}
        lines = ["# Preprocessing data statistics", ""]
        lines.append(
            "Cuts applied: |MLat| in "
            f"[{cfg.get('min_abs_mlat', DEFAULT_MIN_ABS_MLAT)}, "
            f"{cfg.get('max_abs_mlat', DEFAULT_MAX_ABS_MLAT)}] deg, "
            f"causal OMNI propagation lag = {cfg.get('propagation_lag_minutes', 30)} min."
        )
        lines += ["", "## Loader-stage row counts (raw -> after MLat filter)"]
        lines += ["", "| Source | Raw rows | After |MLat| cut | Dropped |", "|---|---|---|---|"]
        for src in ("nightside", "dayside"):
            raw_key = f"{src}_raw_after_b6_anchor" if src == "nightside" else f"{src}_raw_after_ocb_anchor"
            raw_n = self.raw.get(raw_key, 0)
            kept = self.after_loader_filter.get(f"{src}_after_mlat_filter", 0)
            lines.append(f"| {src} | {raw_n:,} | {kept:,} | {raw_n - kept:,} |")
        lines += ["", "## OMNI causal merge"]
        lines += ["", "| Source | Pre-merge | Post-merge | Dropped (no OMNI in tolerance) |", "|---|---|---|---|"]
        for src in ("nightside", "dayside"):
            pre = self.after_loader_filter.get(f"{src}_after_mlat_filter", 0)
            post = self.after_omni_merge.get(f"{src}_after_omni_merge", 0)
            lines.append(f"| {src} | {pre:,} | {post:,} | {pre - post:,} |")
        lines += ["", "## Per-sector final size"]
        lines += ["", "| Sector | Final rows |", "|---|---|"]
        for sector, stats in self.per_sector.items():
            lines.append(f"| {sector} | {stats.get('final', 0):,} |")
        lines += ["", "## Train / val / test split sizes"]
        lines += ["", "| Sector | Train | Val | Test |", "|---|---|---|---|"]
        for sector, stats in self.splits.items():
            lines.append(
                f"| {sector} | {stats.get('train', 0):,} | "
                f"{stats.get('val', 0):,} | {stats.get('test', 0):,} |"
            )
        return "\n".join(lines) + "\n"

DEFAULT_LAG_FEATURES = [
    "Newell_Coupling",
    "5-M_AE_nT",
    "SYM/H_INDEX_nT",
    "BZ__GSM_nT",
    "FLOW_PRESSURE_nPa",
]
DEFAULT_LAG_MINUTES = [5, 10, 15, 20, 25, 30, 45, 60, 90, 120]


def calculate_newell_coupling(df: pd.DataFrame) -> pd.DataFrame:
    required = ["FLOW_SPEED__GSE_km/s", "BY__GSM_nT", "BZ__GSM_nT"]
    if not all(c in df.columns for c in required):
        return df
    out = df.copy()
    v = out["FLOW_SPEED__GSE_km/s"]
    by = out["BY__GSM_nT"]
    bz = out["BZ__GSM_nT"]
    bt = np.sqrt(by**2 + bz**2)
    clock_angle = np.arctan2(by, bz)
    out["Newell_Coupling"] = (v ** (4 / 3)) * (bt ** (2 / 3)) * (np.abs(np.sin(clock_angle / 2.0)) ** (8 / 3))
    # Phase D: additional physics-motivated SW features.
    out["IMF_clock_angle_rad"] = clock_angle
    out["IMF_clock_sin"] = np.sin(clock_angle)
    out["IMF_clock_cos"] = np.cos(clock_angle)
    # Akasofu epsilon (GW) — convert nT -> T (×1e-9), km/s -> m/s (×1e3), and
    # take R_E=7 R_E as the solar-wind coupling length scale. We keep a
    # dimensional-ish value to preserve signal ordering without tripping
    # downstream numerics.
    b_sq = (by**2 + bz**2)
    out["Akasofu_epsilon"] = (b_sq * v) * (np.sin(clock_angle / 2.0) ** 4)
    return out


def add_cyclical_time_features(df: pd.DataFrame, time_col: str = "datetime") -> pd.DataFrame:
    """Encode UT and day-of-year as sin/cos pairs.

    These give linear models a clean way to learn diurnal/seasonal offsets
    without needing splines. Guarded to avoid blowing up existing columns.
    """
    if time_col not in df.columns:
        return df
    out = df.copy()
    ts = pd.to_datetime(out[time_col], format="mixed")
    ut_hours = ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0
    out["UT_sin"] = np.sin(2 * np.pi * ut_hours / 24.0)
    out["UT_cos"] = np.cos(2 * np.pi * ut_hours / 24.0)
    doy = ts.dt.dayofyear + ut_hours / 24.0
    out["DOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["DOY_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return out


def add_running_means(df: pd.DataFrame, window_minutes: int = 60, cadence_minutes: int = 5) -> pd.DataFrame:
    """Add 60-min trailing means for a handful of high-value SW drivers.

    Uses a simple rolling mean on the regularized grid; call this *before*
    causal merging so the means are computed on contiguous OMNI samples.
    """
    out = df.copy()
    window = max(1, int(window_minutes // max(1, cadence_minutes)))
    for col, alias in (
        ("Newell_Coupling", "Newell_60min_mean"),
        ("SYM/H_INDEX_nT", "symH_60min_mean"),
        ("Akasofu_epsilon", "epsilon_60min_mean"),
    ):
        if col in out.columns:
            out[alias] = out[col].rolling(window=window, min_periods=1).mean()
    return out


def regularize_omni_cadence(df: pd.DataFrame, cadence: str = "5min") -> pd.DataFrame:
    return df.set_index("datetime").resample(cadence).first().reset_index()


def compute_flow_pressure_derivative(df: pd.DataFrame, cadence_minutes: int = 5) -> pd.DataFrame:
    """Add dFMP_dt: finite-difference derivative of FLOW_PRESSURE (nPa / min).

    Thesis correlation matrix uses this as a driver feature.
    """
    if "FLOW_PRESSURE_nPa" not in df.columns:
        return df
    out = df.copy()
    out["dFMP_dt"] = out["FLOW_PRESSURE_nPa"].diff() / float(max(1, cadence_minutes))
    return out


def create_lagged_features(
    df: pd.DataFrame,
    features: Sequence[str],
    lag_minutes: Sequence[int],
    cadence_minutes: int = 5,
) -> pd.DataFrame:
    out = df.copy()
    for feature in features:
        if feature not in out.columns:
            continue
        for lag in lag_minutes:
            lag_steps = max(1, int(lag / cadence_minutes))
            out[f"{feature}_lag_{lag}min"] = out[feature].shift(lag_steps)
    return out


def merge_data(
    omni_df: pd.DataFrame,
    ocb_df: pd.DataFrame,
    tolerance: pd.Timedelta = pd.Timedelta("10min"),
    propagation_lag_minutes: int = 30,
) -> pd.DataFrame:
    """Causal merge: only use OMNI data that precedes the OCB observation by >= propagation_lag."""
    logger.info("Merging OCB to causal OMNI drivers with lag=%d minutes", propagation_lag_minutes)
    omni_sorted = omni_df.sort_values("datetime").rename(columns={"datetime": "omni_datetime"}).reset_index(drop=True)
    ocb_sorted = ocb_df.sort_values("datetime").reset_index(drop=True).copy()
    propagation_delta = pd.Timedelta(minutes=propagation_lag_minutes)
    ocb_sorted["driver_datetime"] = ocb_sorted["datetime"] - propagation_delta
    merged = pd.merge_asof(
        ocb_sorted.sort_values("driver_datetime"),
        omni_sorted.sort_values("omni_datetime"),
        left_on="driver_datetime",
        right_on="omni_datetime",
        direction="backward",
        tolerance=tolerance,
    )
    merged = merged.dropna(subset=["FLOW_SPEED__GSE_km/s"]).copy()
    merged["solar_wind_lead_minutes"] = (merged["datetime"] - merged["omni_datetime"]).dt.total_seconds() / 60.0
    merged["requested_propagation_lag_minutes"] = propagation_lag_minutes
    merged["timing_residual_minutes"] = (merged["driver_datetime"] - merged["omni_datetime"]).dt.total_seconds() / 60.0
    return merged.sort_values("datetime").reset_index(drop=True)


def compute_integrity_summary(df: pd.DataFrame) -> Dict[str, object]:
    numeric_missing = df.isna().sum()
    duplicate_timestamps = int(df.duplicated(subset=["datetime"]).sum())
    class_summary = None
    if "ocb_mlat" in df.columns:
        abs_lat = df["ocb_mlat"].abs()
        median = abs_lat.median()
        class_summary = {
            "binary_median_threshold": float(median),
            "below_median_count": int((abs_lat < median).sum()),
            "at_or_above_median_count": int((abs_lat >= median).sum()),
        }
    lead_stats = {}
    if "solar_wind_lead_minutes" in df.columns:
        lead_stats = {
            "min": float(df["solar_wind_lead_minutes"].min()),
            "median": float(df["solar_wind_lead_minutes"].median()),
            "max": float(df["solar_wind_lead_minutes"].max()),
        }
    return {
        "row_count": int(len(df)),
        "duplicate_timestamps": duplicate_timestamps,
        "missing_values": {k: int(v) for k, v in numeric_missing[numeric_missing > 0].items()},
        "class_balance": class_summary,
        "solar_wind_lead_minutes": lead_stats,
    }


def check_data_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    for name, split in zip(["Train", "Val", "Test"], [train, val, test]):
        if len(split) == 0:
            logger.warning("[%s] is empty!", name)
            continue
        logger.info(
            "[%s] Range: %s to %s | Size: %d",
            name,
            split["datetime"].min(),
            split["datetime"].max(),
            len(split),
        )


def process_all_datasets(
    base_dir: str | Path,
    propagation_lag_minutes: int = 30,
    lag_minutes: Sequence[int] = DEFAULT_LAG_MINUTES,
    lag_features: Sequence[str] = DEFAULT_LAG_FEATURES,
    min_abs_mlat: float = DEFAULT_MIN_ABS_MLAT,
    max_abs_mlat: float = DEFAULT_MAX_ABS_MLAT,
    stats: Optional[PreprocessingStats] = None,
) -> Dict[str, pd.DataFrame]:
    base_path = Path(base_dir)
    raw_dir = base_path / "data" / "raw"
    omni = load_omni_data(raw_dir / "OMNI_HRO_5MIN_2996238.csv")
    omni = calculate_newell_coupling(omni)
    omni = regularize_omni_cadence(omni)
    omni = compute_flow_pressure_derivative(omni)
    omni = add_running_means(omni)
    omni = create_lagged_features(omni, lag_features, lag_minutes)

    loader_counts: Dict[str, int] = {}
    nightside = load_nightside_ocb(
        raw_dir / "nightside", raw_dir / "nightside2",
        min_abs_mlat=min_abs_mlat, max_abs_mlat=max_abs_mlat,
        stats=loader_counts,
    )
    dayside = load_dayside_ocb(
        raw_dir / "dayside",
        min_abs_mlat=min_abs_mlat, max_abs_mlat=max_abs_mlat,
        stats=loader_counts,
    )

    merged_nightside = merge_data(omni, nightside, propagation_lag_minutes=propagation_lag_minutes)
    merged_dayside = merge_data(omni, dayside, propagation_lag_minutes=propagation_lag_minutes)
    # Cyclical UT/DOY are derived from the OCB observation timestamp, so they
    # must be computed *after* the causal merge.
    merged_nightside = add_cyclical_time_features(merged_nightside)
    merged_dayside = add_cyclical_time_features(merged_dayside)

    if stats is not None:
        stats.config = {
            "propagation_lag_minutes": int(propagation_lag_minutes),
            "min_abs_mlat": float(min_abs_mlat),
            "max_abs_mlat": float(max_abs_mlat),
        }
        stats.raw = {k: v for k, v in loader_counts.items() if k.endswith("_anchor")}
        stats.after_loader_filter = {k: v for k, v in loader_counts.items() if "after_mlat_filter" in k}
        stats.after_omni_merge = {
            "nightside_after_omni_merge": int(len(merged_nightside)),
            "dayside_after_omni_merge": int(len(merged_dayside)),
        }

    dayside_north = merged_dayside[merged_dayside["is_northern_hemisphere"] == 1].reset_index(drop=True)
    dayside_south = merged_dayside[merged_dayside["is_northern_hemisphere"] == 0].reset_index(drop=True)
    nightside_north = merged_nightside[merged_nightside["is_northern_hemisphere"] == 1].reset_index(drop=True)
    nightside_south = merged_nightside[merged_nightside["is_northern_hemisphere"] == 0].reset_index(drop=True)
    global_north = pd.concat([dayside_north, nightside_north], ignore_index=True)
    global_south = pd.concat([dayside_south, nightside_south], ignore_index=True)

    datasets = {
        "dayside_north": dayside_north,
        "dayside_south": dayside_south,
        "nightside_north": nightside_north,
        "nightside_south": nightside_south,
        "global_north": global_north,
        "global_south": global_south,
    }
    for name, df in datasets.items():
        datasets[name] = df.sort_values("datetime").assign(year=lambda x: x["datetime"].dt.year).reset_index(drop=True)
    if stats is not None:
        stats.per_sector = {name: {"final": int(len(df))} for name, df in datasets.items()}
    return datasets


def save_processed_splits(
    datasets: Dict[str, pd.DataFrame],
    base_dir: str | Path,
    propagation_lag_minutes: int,
    lag_minutes: Sequence[int],
    stats: Optional[PreprocessingStats] = None,
) -> None:
    base_path = Path(base_dir)
    output_dir = base_path / "data" / "processed"
    output_dir.mkdir(exist_ok=True, parents=True)
    integrity: Dict[str, object] = {}
    config = default_temporal_split_config()

    split_sizes: Dict[str, Dict[str, int]] = {}
    for name, df in datasets.items():
        logger.info("Processing split: %s", name.upper())
        split_indices = apply_temporal_split(df, config)
        train_df = df.iloc[split_indices["train_idx"]].reset_index(drop=True)
        val_df = df.iloc[split_indices["val_idx"]].reset_index(drop=True)
        test_df = df.iloc[split_indices["test_idx"]].reset_index(drop=True)
        check_data_splits(train_df, val_df, test_df)
        train_df.to_csv(output_dir / f"train_{name}.csv", index=False)
        val_df.to_csv(output_dir / f"val_{name}.csv", index=False)
        test_df.to_csv(output_dir / f"test_{name}.csv", index=False)
        integrity[name] = {
            "full": compute_integrity_summary(df),
            "train": compute_integrity_summary(train_df),
            "val": compute_integrity_summary(val_df),
            "test": compute_integrity_summary(test_df),
        }
        split_sizes[name] = {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        }

    integrity["_config"] = {
        "propagation_lag_minutes": propagation_lag_minutes,
        "lag_minutes": list(lag_minutes),
        "split_config": config.__dict__,
    }
    with open(output_dir / "data_integrity_summary.json", "w") as f:
        json.dump(integrity, f, indent=2)

    if stats is not None:
        stats.splits = split_sizes
        with open(output_dir / "preprocessing_stats.json", "w") as f:
            json.dump(stats.to_dict(), f, indent=2)
        with open(output_dir / "preprocessing_stats.md", "w") as f:
            f.write(stats.to_markdown())

    logger.info("Saved processed splits and integrity summary.")
