"""Verify YAML split_config knobs actually reach the dataset bundle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ocb.data.splits import TemporalSplitConfig, default_temporal_split_config
from ocb.models.train import _resolve_split_config


def test_resolve_split_config_uses_yaml_overrides() -> None:
    cfg = {
        "split_config": {
            "train_start": "1990-01-01",
            "train_end": "1999-12-31 23:59:59",
            "val_start": "2000-01-01",
            "val_end": "2001-12-31 23:59:59",
            "test_start": "2002-01-01",
            "test_end": "2003-12-31 23:59:59",
            "gap_hours": 6,
            "cv_splits": 7,
            "random_state": 7,
        }
    }
    out = _resolve_split_config(cfg)
    assert isinstance(out, TemporalSplitConfig)
    assert out.train_start == "1990-01-01"
    assert out.train_end == "1999-12-31 23:59:59"
    assert out.gap_hours == 6
    assert out.cv_splits == 7
    assert out.random_state == 7


def test_resolve_split_config_defaults_when_missing() -> None:
    out = _resolve_split_config(None)
    defaults = default_temporal_split_config()
    assert out == defaults


def test_resolve_split_config_partial_override() -> None:
    out = _resolve_split_config({"split_config": {"cv_splits": 3}})
    defaults = default_temporal_split_config()
    assert out.cv_splits == 3
    assert out.train_start == defaults.train_start
    assert out.train_end == defaults.train_end
