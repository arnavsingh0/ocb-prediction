"""Data processing: merging, feature engineering, and dataset construction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from ocb.data.loading import load_dayside_ocb, load_nightside_ocb, load_omni_data
from ocb.data.splits import apply_temporal_split, default_temporal_split_config

logger = logging.getLogger(__name__)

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
    return out


def regularize_omni_cadence(df: pd.DataFrame, cadence: str = "5min") -> pd.DataFrame:
    return df.set_index("datetime").resample(cadence).first().reset_index()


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
) -> Dict[str, pd.DataFrame]:
    base_path = Path(base_dir)
    raw_dir = base_path / "data" / "raw"
    omni = load_omni_data(raw_dir / "OMNI_HRO_5MIN_2996238.csv")
    omni = calculate_newell_coupling(omni)
    omni = regularize_omni_cadence(omni)
    omni = create_lagged_features(omni, lag_features, lag_minutes)

    nightside = load_nightside_ocb(raw_dir / "nightside", raw_dir / "nightside2")
    dayside = load_dayside_ocb(raw_dir / "dayside")

    merged_nightside = merge_data(omni, nightside, propagation_lag_minutes=propagation_lag_minutes)
    merged_dayside = merge_data(omni, dayside, propagation_lag_minutes=propagation_lag_minutes)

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
    return datasets


def save_processed_splits(
    datasets: Dict[str, pd.DataFrame],
    base_dir: str | Path,
    propagation_lag_minutes: int,
    lag_minutes: Sequence[int],
) -> None:
    base_path = Path(base_dir)
    output_dir = base_path / "data" / "processed"
    output_dir.mkdir(exist_ok=True, parents=True)
    integrity: Dict[str, object] = {}
    config = default_temporal_split_config()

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

    integrity["_config"] = {
        "propagation_lag_minutes": propagation_lag_minutes,
        "lag_minutes": list(lag_minutes),
        "split_config": config.__dict__,
    }
    with open(output_dir / "data_integrity_summary.json", "w") as f:
        json.dump(integrity, f, indent=2)
    logger.info("Saved processed splits and integrity summary.")
