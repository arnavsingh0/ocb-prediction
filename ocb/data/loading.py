"""Data loading utilities for OMNI solar wind and OCB observation files."""

from __future__ import annotations

import glob
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ocb import DATASET_NAMES, TIME_COLUMN, PreparedFeatures

logger = logging.getLogger(__name__)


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


def _finalize_ocb_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.dropna(subset=["datetime", "ocb_mlat", "ocb_mlt"]).copy()
    out = out[(out["ocb_mlat"].abs() >= 30) & (out["ocb_mlat"].abs() <= 90)].copy()
    out["is_northern_hemisphere"] = (out["ocb_mlat"] > 0).astype(int)
    if out["datetime"].dt.tz is not None:
        out["datetime"] = out["datetime"].dt.tz_localize(None)
    return out.sort_values("datetime").reset_index(drop=True)


def load_nightside_ocb(data_dir_1: str | os.PathLike[str], data_dir_2: str | os.PathLike[str]) -> pd.DataFrame:
    logger.info("Loading nightside OCB data")
    all_dfs: List[pd.DataFrame] = []
    for data_dir, has_index_col in [(data_dir_1, False), (data_dir_2, True)]:
        if not os.path.exists(data_dir):
            continue
        for file_path in glob.glob(os.path.join(data_dir, "n_*.txt")):
            year_str = os.path.basename(file_path).split("_")[1].split(".")[0]
            if not year_str.isdigit():
                continue
            year_start = datetime(int(year_str), 1, 1)
            cols = []
            for i in range(1, 8):
                cols.extend([f"date{i}", f"geo_lat{i}", f"geo_long{i}", f"mag_lat{i}", f"mag_long{i}", f"mlt{i}"])
                if has_index_col:
                    cols.append(f"index{i}")
            if not has_index_col:
                cols.append("trailing_index")
            df = pd.read_csv(file_path, delim_whitespace=True, names=cols, low_memory=False)
            long_dfs = []
            for i in range(1, 8):
                temp = df[[f"date{i}", f"mag_lat{i}", f"mlt{i}"]].copy()
                temp.columns = ["seconds_of_year", "ocb_mlat", "ocb_mlt"]
                temp["datetime"] = year_start + pd.to_timedelta(temp["seconds_of_year"], unit="s")
                long_dfs.append(temp[["datetime", "ocb_mlat", "ocb_mlt"]])
            all_dfs.append(pd.concat(long_dfs, ignore_index=True))
    if not all_dfs:
        raise ValueError("No nightside OCB data loaded.")
    return _finalize_ocb_frame(pd.concat(all_dfs, ignore_index=True))


def load_dayside_ocb(data_dir: str | os.PathLike[str]) -> pd.DataFrame:
    logger.info("Loading dayside OCB data from %s", data_dir)
    all_dfs: List[pd.DataFrame] = []
    if not os.path.exists(data_dir):
        raise ValueError(f"Dayside data directory not found: {data_dir}")
    for file_path in glob.glob(os.path.join(data_dir, "d_*.txt")):
        year_str = os.path.basename(file_path).split("_")[1].split(".")[0]
        if not year_str.isdigit():
            continue
        year_start = datetime(int(year_str), 1, 1)
        df = pd.read_csv(
            file_path,
            delim_whitespace=True,
            low_memory=False,
            names=[
                "EQB_Date", "EQB_glat", "EQB_glon", "EQB_mlat", "EQB_mlon", "EQB_mlt", "sc1",
                "SUB_Date", "SUB_glat", "SUB_glon", "SUB_mlat", "SUB_mlon", "SUB_mlt", "sc2",
                "OCB_Date", "OCB_glat", "OCB_glon", "OCB_mlat", "OCB_mlon", "OCB_mlt", "sc3",
            ],
        )
        for column in ("EQB_Date", "SUB_Date", "OCB_Date"):
            df[column] = pd.to_timedelta(df[column], unit="s") + pd.Timestamp(year_start)
        df = df.rename(columns={"OCB_Date": "datetime", "OCB_mlat": "ocb_mlat", "OCB_mlt": "ocb_mlt"})
        cols_to_drop = [c for c in df.columns if c.startswith(("EQB_", "SUB_", "sc", "OCB_g", "OCB_mlo"))]
        df = df.drop(columns=cols_to_drop, errors="ignore")
        all_dfs.append(df)
    if not all_dfs:
        raise ValueError("No dayside OCB data loaded.")
    return _finalize_ocb_frame(pd.concat(all_dfs, ignore_index=True))
