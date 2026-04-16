"""Tests for temporal splitting: verify no temporal leakage and correct boundaries."""

import numpy as np
import pandas as pd
import pytest

from ocb.data.splits import (
    TemporalSplitConfig,
    apply_temporal_split,
    build_blocked_time_series_folds,
    build_random_split_indices,
)


@pytest.fixture
def sample_df():
    dates = pd.date_range("1990-01-01", "2012-12-31", freq="D")
    return pd.DataFrame({"datetime": dates, "value": np.random.randn(len(dates))})


def test_temporal_split_no_overlap(sample_df):
    """Train, val, and test sets must not overlap in time."""
    config = TemporalSplitConfig()
    indices = apply_temporal_split(sample_df, config)
    train_times = sample_df.iloc[indices["train_idx"]]["datetime"]
    val_times = sample_df.iloc[indices["val_idx"]]["datetime"]
    test_times = sample_df.iloc[indices["test_idx"]]["datetime"]
    assert train_times.max() < val_times.min(), "Train must end before val starts"
    assert val_times.max() < test_times.min(), "Val must end before test starts"


def test_temporal_split_covers_all_data(sample_df):
    """All indices should be covered (no data lost)."""
    config = TemporalSplitConfig(train_start="1990-01-01", test_end="2012-12-31 23:59:59")
    indices = apply_temporal_split(sample_df, config)
    total = len(indices["train_idx"]) + len(indices["val_idx"]) + len(indices["test_idx"])
    assert total == len(sample_df)


def test_temporal_split_no_leakage(sample_df):
    """No index should appear in both train and test."""
    config = TemporalSplitConfig()
    indices = apply_temporal_split(sample_df, config)
    train_set = set(indices["train_idx"].tolist())
    test_set = set(indices["test_idx"].tolist())
    assert train_set.isdisjoint(test_set), "Train and test indices must not overlap"


def test_blocked_cv_folds_temporal_order(sample_df):
    """Each CV fold's validation set must come after its training set."""
    config = TemporalSplitConfig()
    indices = apply_temporal_split(sample_df, config)
    train_df = sample_df.iloc[indices["train_idx"]].reset_index(drop=True)
    folds = build_blocked_time_series_folds(train_df, np.arange(len(train_df)), gap_hours=1, n_splits=3)
    for tr_idx, va_idx in folds:
        train_times = pd.to_datetime(train_df.iloc[tr_idx]["datetime"])
        val_times = pd.to_datetime(train_df.iloc[va_idx]["datetime"])
        assert train_times.max() < val_times.min(), "CV fold train must precede validation"


def test_random_split_sizes(sample_df):
    """Random split should produce correct train/test proportions."""
    indices = build_random_split_indices(sample_df, test_size=0.2, random_state=42)
    total = len(indices["train_idx"]) + len(indices["test_idx"])
    assert total == len(sample_df)
    test_frac = len(indices["test_idx"]) / total
    assert 0.15 < test_frac < 0.25
