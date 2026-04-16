"""Temporal data splitting and blocked time-series cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ocb import DATASET_NAMES, TIME_COLUMN


@dataclass(frozen=True)
class TemporalSplitConfig:
    train_start: str = "1983-01-01"
    train_end: str = "2004-12-31 23:59:59"
    val_start: str = "2005-01-01"
    val_end: str = "2007-12-31 23:59:59"
    test_start: str = "2008-01-01"
    test_end: str = "2012-12-31 23:59:59"
    gap_hours: int = 1
    cv_splits: int = 5
    random_state: int = 42


def default_temporal_split_config() -> TemporalSplitConfig:
    return TemporalSplitConfig()


def apply_temporal_split(
    df: pd.DataFrame,
    config: TemporalSplitConfig | None = None,
    time_col: str = TIME_COLUMN,
) -> Dict[str, np.ndarray]:
    config = config or default_temporal_split_config()
    ordered = df.copy()
    ordered[time_col] = pd.to_datetime(ordered[time_col], format="mixed")
    ordered = ordered.sort_values(time_col).reset_index(drop=True)
    train_mask = (ordered[time_col] >= config.train_start) & (ordered[time_col] <= config.train_end)
    val_mask = (ordered[time_col] >= config.val_start) & (ordered[time_col] <= config.val_end)
    test_mask = (ordered[time_col] >= config.test_start) & (ordered[time_col] <= config.test_end)
    return {
        "train_idx": np.flatnonzero(train_mask.to_numpy()),
        "val_idx": np.flatnonzero(val_mask.to_numpy()),
        "test_idx": np.flatnonzero(test_mask.to_numpy()),
    }


def build_blocked_time_series_folds(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    gap_hours: int = 1,
    n_splits: int = 5,
    time_col: str = TIME_COLUMN,
    min_train_years: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    train_df[time_col] = pd.to_datetime(train_df[time_col], format="mixed")
    years = sorted(train_df[time_col].dt.year.unique().tolist())
    if len(years) < (n_splits + min_train_years):
        raise ValueError("Not enough years to construct blocked temporal CV folds.")
    year_chunks = [chunk.tolist() for chunk in np.array_split(years[min_train_years:], n_splits) if len(chunk) > 0]
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    gap_delta = pd.Timedelta(hours=gap_hours)
    for chunk in year_chunks:
        val_start_year = int(chunk[0])
        val_years = set(int(y) for y in chunk)
        val_mask = train_df[time_col].dt.year.isin(val_years)
        if not val_mask.any():
            continue
        val_start_time = train_df.loc[val_mask, time_col].min()
        train_mask = train_df[time_col] < (val_start_time - gap_delta)
        train_mask &= train_df[time_col].dt.year < val_start_year
        tr_idx = np.flatnonzero(train_mask.to_numpy())
        va_idx = np.flatnonzero(val_mask.to_numpy())
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        folds.append((tr_idx, va_idx))
    if not folds:
        raise ValueError("Unable to build any blocked temporal CV folds.")
    return folds


def build_random_split_indices(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    all_idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(all_idx, test_size=test_size, shuffle=True, random_state=random_state)
    return {"train_idx": np.sort(train_idx), "test_idx": np.sort(test_idx)}


def summarize_split(
    df: pd.DataFrame,
    split_indices: Dict[str, np.ndarray],
    time_col: str = TIME_COLUMN,
) -> Dict[str, Dict[str, str | int]]:
    out: Dict[str, Dict[str, str | int]] = {}
    for split_name, indices in split_indices.items():
        subset = df.iloc[indices]
        if len(subset) == 0:
            out[split_name] = {"count": 0}
            continue
        subset_times = pd.to_datetime(subset[time_col], format="mixed")
        out[split_name] = {"count": int(len(subset)), "start": str(subset_times.min()), "end": str(subset_times.max())}
    return out


def dataset_split_configs() -> Dict[str, TemporalSplitConfig]:
    return {name: default_temporal_split_config() for name in DATASET_NAMES}
