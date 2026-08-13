"""Data loading utilities for OMNI solar wind and OCB observation files.

SSUSI/IMAGE-FUV nightside files pack up to seven auroral boundary crossings per
pass. We adopt the conventional index->name mapping used in DMSP SSUSI
processing (e.g., Sotirelis & Newell):

    1 -> b1    poleward boundary of diffuse aurora (equatorward edge of oval)
    2 -> b2e   equatorward edge of the bright (structured) oval
    3 -> b2i   ion-derived equatorward boundary of the oval (frequently used)
    4 -> b3a   first poleward peak
    5 -> b3b   second poleward peak
    6 -> b5    poleward edge of structured emission
    7 -> b6    poleward boundary (open/closed boundary, OCB)

We keep b6 as the OCB target and expose b1..b5/b2i as auxiliary wide columns
(e.g. b2i_mag_lat) so downstream modelling can use them as predictors.
"""

from __future__ import annotations

import glob
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ocb import DATASET_NAMES, TIME_COLUMN, PreparedFeatures

logger = logging.getLogger(__name__)


SSUSI_BOUNDARY_NAMES: List[str] = ["b1", "b2e", "b2i", "b3a", "b3b", "b5", "b6"]
OCB_BOUNDARY_NAME: str = "b6"


def ensure_datetime(df: pd.DataFrame, time_col: str = TIME_COLUMN) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], format="mixed")
    return out.sort_values(time_col).reset_index(drop=True)


def load_processed_split_frames(base_dir: Path, dataset_name: str) -> Dict[str, pd.DataFrame]:
    processed_dir = base_dir / "data" / "processed"
    return {
        split: ensure_datetime(pd.read_csv(processed_dir / f"{split}_{dataset_name}.csv"))
        for split in ("train", "val", "test")
    }


def load_combined_processed_dataset(base_dir: Path, dataset_name: str) -> pd.DataFrame:
    frames = load_processed_split_frames(base_dir, dataset_name)
    return ensure_datetime(pd.concat(frames.values(), ignore_index=True))


def load_all_processed_datasets(
    base_dir: Path,
    dataset_names: Sequence[str] = DATASET_NAMES,
) -> Dict[str, pd.DataFrame]:
    return {name: load_combined_processed_dataset(base_dir, name) for name in dataset_names}


def build_feature_transformer(impute_strategy: str = "median") -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=impute_strategy)),
            ("scaler", StandardScaler()),
        ]
    )


def prepare_feature_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: Sequence[str],
    impute_strategy: str = "median",
) -> PreparedFeatures:
    transformer = build_feature_transformer(impute_strategy=impute_strategy)
    x_train = transformer.fit_transform(train_df.loc[:, feature_columns])
    x_val = transformer.transform(val_df.loc[:, feature_columns])
    x_test = transformer.transform(test_df.loc[:, feature_columns])
    return PreparedFeatures(
        feature_columns=list(feature_columns),
        transformer=transformer,
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
    )


def load_omni_data(filepath: str | os.PathLike[str]) -> pd.DataFrame:
    logger.info("Loading OMNI data from %s", filepath)
    df = pd.read_csv(filepath, comment="#")
    time_col = "EPOCH_TIME_yyyy-mm-ddThh:mm:ss.sssZ"
    if time_col not in df.columns:
        raise ValueError(f"Time column {time_col} not found in OMNI data")
    df["datetime"] = pd.to_datetime(df[time_col])
    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_localize(None)
    df = df.sort_values("datetime").reset_index(drop=True)
    fill_values = [99.99, 999.9, 9999.99, 99999.9, 999999, 99999.0]
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            for value in fill_values:
                df.loc[np.isclose(df[col], value, rtol=1e-5, atol=1e-5), col] = np.nan
    if "5-M_AE_nT" in df.columns:
        df.loc[df["5-M_AE_nT"] > 5000, "5-M_AE_nT"] = np.nan
    if "FLOW_SPEED__GSE_km/s" in df.columns:
        df.loc[df["FLOW_SPEED__GSE_km/s"] > 3000, "FLOW_SPEED__GSE_km/s"] = np.nan
    return df


DEFAULT_MIN_ABS_MLAT: float = 40.0
DEFAULT_MAX_ABS_MLAT: float = 90.0


def _finalize_ocb_frame(
    df: pd.DataFrame,
    min_abs_mlat: float = DEFAULT_MIN_ABS_MLAT,
    max_abs_mlat: float = DEFAULT_MAX_ABS_MLAT,
) -> pd.DataFrame:
    out = df.dropna(subset=["datetime", "ocb_mlat", "ocb_mlt"]).copy()
    abs_lat = out["ocb_mlat"].abs()
    out = out[(abs_lat >= float(min_abs_mlat)) & (abs_lat <= float(max_abs_mlat))].copy()
    out["is_northern_hemisphere"] = (out["ocb_mlat"] > 0).astype(int)
    if out["datetime"].dt.tz is not None:
        out["datetime"] = out["datetime"].dt.tz_localize(None)
    return out.sort_values("datetime").reset_index(drop=True)


def _parse_nightside_file(file_path: str, has_index_col: bool) -> pd.DataFrame:
    """Parse a single SSUSI nightside year file into a wide per-timestamp frame.

    Each input row contains up to seven boundary crossings from one pass,
    anchored on b6 (OCB). Boundaries with index == -1 are missing; we keep
    the row if b6 is present and promote the remaining b1..b5/b2i columns as
    auxiliary features.
    """
    basename = os.path.basename(file_path)
    year_str = basename.split("_")[1].split(".")[0]
    if not year_str.isdigit():
        return pd.DataFrame()
    year_start = datetime(int(year_str), 1, 1)

    cols: List[str] = []
    for i, name in enumerate(SSUSI_BOUNDARY_NAMES, start=1):
        cols.extend([
            f"{name}_seconds",
            f"{name}_geo_lat",
            f"{name}_geo_long",
            f"{name}_mag_lat",
            f"{name}_mag_long",
            f"{name}_mlt",
        ])
        if has_index_col:
            cols.append(f"{name}_index")
    if not has_index_col:
        cols.append("trailing_index")

    df = pd.read_csv(file_path, sep=r"\s+", names=cols, low_memory=False, header=None)
    if df.empty:
        return df

    # -1 in the seconds-of-year column means a missing/invalid crossing for that boundary.
    for name in SSUSI_BOUNDARY_NAMES:
        sec = f"{name}_seconds"
        mask = df[sec] < 0
        for suffix in ("seconds", "geo_lat", "geo_long", "mag_lat", "mag_long", "mlt"):
            df.loc[mask, f"{name}_{suffix}"] = np.nan

    # Require b6 (OCB) to be present on the row; that becomes the timestamp anchor.
    df = df.dropna(subset=[f"{OCB_BOUNDARY_NAME}_seconds"]).copy()
    if df.empty:
        return df

    df["datetime"] = (
        pd.Timestamp(year_start) + pd.to_timedelta(df[f"{OCB_BOUNDARY_NAME}_seconds"], unit="s")
    )

    # Record each auxiliary boundary's time offset relative to b6 (seconds).
    for name in SSUSI_BOUNDARY_NAMES:
        df[f"{name}_time_offset_s"] = df[f"{name}_seconds"] - df[f"{OCB_BOUNDARY_NAME}_seconds"]

    # Expose the OCB target columns using the common naming.
    df["ocb_mlat"] = df[f"{OCB_BOUNDARY_NAME}_mag_lat"]
    df["ocb_mlt"] = df[f"{OCB_BOUNDARY_NAME}_mlt"]

    keep_cols = ["datetime", "ocb_mlat", "ocb_mlt"]
    for name in SSUSI_BOUNDARY_NAMES:
        keep_cols.extend([
            f"{name}_mag_lat",
            f"{name}_mlt",
            f"{name}_geo_lat",
            f"{name}_geo_long",
            f"{name}_mag_long",
            f"{name}_time_offset_s",
        ])
    return df[keep_cols]


def load_nightside_ocb(
    data_dir_1: str | os.PathLike[str],
    data_dir_2: str | os.PathLike[str],
    min_abs_mlat: float = DEFAULT_MIN_ABS_MLAT,
    max_abs_mlat: float = DEFAULT_MAX_ABS_MLAT,
    stats: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Load SSUSI nightside OCB files using standard b1..b6 boundary mapping.

    ``stats`` is an optional mutable dict that the caller can pass in to
    capture intermediate row counts for the preprocessing report.
    """
    logger.info("Loading nightside OCB data (standard SSUSI b1..b6 mapping)")
    all_dfs: List[pd.DataFrame] = []
    raw_total = 0
    for data_dir, has_index_col in [(data_dir_1, False), (data_dir_2, True)]:
        if not data_dir or not os.path.exists(str(data_dir)):
            continue
        for file_path in sorted(glob.glob(os.path.join(str(data_dir), "n_*.txt"))):
            parsed = _parse_nightside_file(file_path, has_index_col=has_index_col)
            if not parsed.empty:
                raw_total += len(parsed)
                all_dfs.append(parsed)
    if not all_dfs:
        raise ValueError("No nightside OCB data loaded.")
    combined = pd.concat(all_dfs, ignore_index=True)
    finalized = _finalize_ocb_frame(combined, min_abs_mlat=min_abs_mlat, max_abs_mlat=max_abs_mlat)
    if stats is not None:
        stats["nightside_raw_after_b6_anchor"] = int(raw_total)
        stats["nightside_after_mlat_filter"] = int(len(finalized))
        stats["nightside_dropped_by_mlat_filter"] = int(raw_total - len(finalized))
    return finalized


def load_dayside_ocb(
    data_dir: str | os.PathLike[str],
    min_abs_mlat: float = DEFAULT_MIN_ABS_MLAT,
    max_abs_mlat: float = DEFAULT_MAX_ABS_MLAT,
    stats: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Load IMAGE-FUV dayside files, keeping EQB/SUB auxiliary boundary columns."""
    logger.info("Loading dayside OCB data from %s", data_dir)
    all_dfs: List[pd.DataFrame] = []
    raw_total = 0
    if not os.path.exists(str(data_dir)):
        raise ValueError(f"Dayside data directory not found: {data_dir}")
    for file_path in sorted(glob.glob(os.path.join(str(data_dir), "d_*.txt"))):
        basename = os.path.basename(file_path)
        year_str = basename.split("_")[1].split(".")[0]
        if not year_str.isdigit():
            continue
        year_start = datetime(int(year_str), 1, 1)
        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            low_memory=False,
            header=None,
            names=[
                "EQB_seconds", "EQB_glat", "EQB_glon", "EQB_mlat", "EQB_mlon", "EQB_mlt", "EQB_sc",
                "SUB_seconds", "SUB_glat", "SUB_glon", "SUB_mlat", "SUB_mlon", "SUB_mlt", "SUB_sc",
                "OCB_seconds", "OCB_glat", "OCB_glon", "OCB_mlat", "OCB_mlon", "OCB_mlt", "OCB_sc",
            ],
        )
        if df.empty:
            continue
        for prefix in ("EQB", "SUB", "OCB"):
            mask = df[f"{prefix}_seconds"] < 0
            for suffix in ("seconds", "glat", "glon", "mlat", "mlon", "mlt"):
                df.loc[mask, f"{prefix}_{suffix}"] = np.nan
        df = df.dropna(subset=["OCB_seconds"]).copy()
        if df.empty:
            continue
        df["datetime"] = pd.Timestamp(year_start) + pd.to_timedelta(df["OCB_seconds"], unit="s")
        df["ocb_mlat"] = df["OCB_mlat"]
        df["ocb_mlt"] = df["OCB_mlt"]
        for prefix in ("EQB", "SUB"):
            df[f"{prefix}_time_offset_s"] = df[f"{prefix}_seconds"] - df["OCB_seconds"]
        keep = [
            "datetime", "ocb_mlat", "ocb_mlt",
            "EQB_mlat", "EQB_mlt", "EQB_time_offset_s",
            "SUB_mlat", "SUB_mlt", "SUB_time_offset_s",
        ]
        sub_df = df[keep]
        raw_total += len(sub_df)
        all_dfs.append(sub_df)
    if not all_dfs:
        raise ValueError("No dayside OCB data loaded.")
    finalized = _finalize_ocb_frame(
        pd.concat(all_dfs, ignore_index=True),
        min_abs_mlat=min_abs_mlat,
        max_abs_mlat=max_abs_mlat,
    )
    if stats is not None:
        stats["dayside_raw_after_ocb_anchor"] = int(raw_total)
        stats["dayside_after_mlat_filter"] = int(len(finalized))
        stats["dayside_dropped_by_mlat_filter"] = int(raw_total - len(finalized))
    return finalized
