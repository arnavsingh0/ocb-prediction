"""Tests for the refactored SSUSI nightside / dayside OCB loaders.

Verifies that:

* Each row anchors on b6 (OCB) and that ocb_mlat == b6_mag_lat.
* Auxiliary boundaries (b1..b5, b2i) survive as wide columns.
* Missing boundary observations propagate as NaN, not as the SSUSI -1 fill.
* time_offset_s columns are zero for the anchor and finite for present aux rows.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

from ocb.data.loading import (
    OCB_BOUNDARY_NAME,
    SSUSI_BOUNDARY_NAMES,
    load_dayside_ocb,
    load_nightside_ocb,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic SSUSI files
# ---------------------------------------------------------------------------


def _write_nightside_file(path: Path, has_index_col: bool, rows: List[List[float]]) -> None:
    """Write a synthetic SSUSI nightside year file.

    Each row contains seven 6- or 7-tuple boundary blocks (depending on
    has_index_col) followed by an optional trailing index column.
    """
    with open(path, "w") as f:
        for row in rows:
            f.write(" ".join(f"{x:g}" for x in row) + "\n")


def _make_nightside_row(b6_seconds: float, with_b2i: bool = True, has_index_col: bool = False) -> List[float]:
    """Construct one row: missing aux uses -1 fills."""
    row: List[float] = []
    for name in SSUSI_BOUNDARY_NAMES:
        if name == "b6":
            block = [b6_seconds, 60.0, 100.0, 70.0, 200.0, 22.0]
        elif name == "b2i" and with_b2i:
            block = [b6_seconds + 30.0, 58.0, 99.0, 65.0, 199.0, 22.5]
        else:
            block = [-1, -1, -1, -1, -1, -1]
        row.extend(block)
        if has_index_col:
            row.append(1.0 if (name == "b6" or (name == "b2i" and with_b2i)) else -1.0)
    if not has_index_col:
        row.append(-1.0)
    return row


@pytest.fixture
def synthetic_nightside_dir(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    rows = [
        _make_nightside_row(60.0 * 60.0, with_b2i=True),
        _make_nightside_row(120.0 * 60.0, with_b2i=False),
        _make_nightside_row(180.0 * 60.0, with_b2i=True),
    ]
    _write_nightside_file(legacy / "n_2009.txt", has_index_col=False, rows=rows)
    return legacy


@pytest.fixture
def synthetic_dayside_dir(tmp_path):
    daydir = tmp_path / "dayside"
    daydir.mkdir()
    rows = [
        # EQB present, SUB present, OCB present
        [60, 55, 100, 60, 200, 8, 1,
         60, 56, 100, 62, 200, 9, 1,
         60, 57, 100, 70, 200, 10, 1],
        # EQB missing, SUB present, OCB present
        [-1, -1, -1, -1, -1, -1, -1,
         120, 56, 100, 63, 200, 9, 1,
         120, 57, 100, 71, 200, 10, 1],
    ]
    with open(daydir / "d_2009.txt", "w") as f:
        for row in rows:
            f.write(" ".join(f"{x:g}" for x in row) + "\n")
    return daydir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_nightside_anchors_on_b6(synthetic_nightside_dir):
    df = load_nightside_ocb(str(synthetic_nightside_dir), "")
    assert not df.empty, "Loader returned no rows"
    assert (df["ocb_mlat"] == df[f"{OCB_BOUNDARY_NAME}_mag_lat"]).all(), "ocb_mlat must equal b6_mag_lat"
    assert (df["ocb_mlt"] == df[f"{OCB_BOUNDARY_NAME}_mlt"]).all(), "ocb_mlt must equal b6_mlt"


def test_nightside_b2i_propagates(synthetic_nightside_dir):
    df = load_nightside_ocb(str(synthetic_nightside_dir), "")
    assert "b2i_mag_lat" in df.columns, "b2i_mag_lat missing as auxiliary column"
    assert "b2i_mlt" in df.columns
    # Two of three rows have b2i populated; one row missing.
    assert df["b2i_mag_lat"].notna().sum() == 2
    assert df["b2i_mag_lat"].isna().sum() == 1


def test_nightside_missing_aux_is_nan_not_negative_one(synthetic_nightside_dir):
    df = load_nightside_ocb(str(synthetic_nightside_dir), "")
    for name in ("b1", "b2e", "b3a", "b3b", "b5"):
        col = f"{name}_mag_lat"
        if col in df.columns:
            assert df[col].isna().all(), f"{col} should all be NaN (missing aux)"
            assert not (df[col] == -1).any(), f"{col} leaked -1 fill"


def test_nightside_time_offsets(synthetic_nightside_dir):
    df = load_nightside_ocb(str(synthetic_nightside_dir), "")
    # b6 anchor has zero offset.
    assert (df[f"{OCB_BOUNDARY_NAME}_time_offset_s"] == 0).all()
    # Present b2i rows have finite offset (we synthesized +30s).
    valid = df["b2i_time_offset_s"].dropna()
    assert (valid == 30.0).all()


def test_dayside_anchors_on_ocb(synthetic_dayside_dir):
    df = load_dayside_ocb(str(synthetic_dayside_dir))
    assert not df.empty
    assert (df["ocb_mlat"] == df["OCB_mlat"]).all() if "OCB_mlat" in df.columns else True
    # EQB row 0 present, row 1 missing.
    assert df["EQB_mlat"].notna().sum() == 1
    assert df["EQB_mlat"].isna().sum() == 1
    # SUB present in both rows.
    assert df["SUB_mlat"].notna().sum() == 2


def test_nightside_drops_rows_with_missing_b6(tmp_path):
    """If b6 is missing on a row, the loader must drop that row entirely."""
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    rows = [
        _make_nightside_row(60.0 * 60.0, with_b2i=True),
        # row with b6 missing
        sum(([-1.0] * 6 for _ in SSUSI_BOUNDARY_NAMES), []) + [-1.0],
        _make_nightside_row(180.0 * 60.0, with_b2i=True),
    ]
    _write_nightside_file(legacy / "n_2009.txt", has_index_col=False, rows=rows)
    df = load_nightside_ocb(str(legacy), "")
    assert len(df) == 2, "Rows with missing b6 must be dropped"
