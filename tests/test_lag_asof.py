"""Verify ``add_lagged_columns`` handles non-uniform cadence correctly.

The old shift()-based implementation silently produced wrong lags on
sparsely-sampled data. The asof-based fix should match the naive shift
on a strictly uniform grid, but produce sensible lookups when timestamps
are irregular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ocb.models.variants import add_lagged_columns


def _uniform_frame(n: int = 12, cadence_min: int = 5) -> pd.DataFrame:
    base = pd.Timestamp("2010-01-01")
    return pd.DataFrame({
        "datetime": [base + pd.Timedelta(minutes=cadence_min * i) for i in range(n)],
        "ocb_mlat": np.arange(n, dtype=float),
    })


def test_uniform_cadence_matches_naive_shift():
    df = _uniform_frame(n=12, cadence_min=5)
    out, added = add_lagged_columns(
        df, ["ocb_mlat"], lag_minutes=[5, 15], gap_minutes=0, cadence_minutes=5,
    )
    # Lag 5 = previous row; lag 15 = row three back.
    expected_5 = df["ocb_mlat"].shift(1)
    expected_15 = df["ocb_mlat"].shift(3)
    np.testing.assert_array_equal(
        out["ocb_mlat_lag_5min"].fillna(-1).to_numpy(),
        expected_5.fillna(-1).to_numpy(),
    )
    np.testing.assert_array_equal(
        out["ocb_mlat_lag_15min"].fillna(-1).to_numpy(),
        expected_15.fillna(-1).to_numpy(),
    )
    assert "ocb_mlat_lag_5min" in added


def test_irregular_cadence_uses_timestamp_lookup():
    base = pd.Timestamp("2010-01-01 00:00:00")
    times = [
        base,
        base + pd.Timedelta(minutes=5),
        base + pd.Timedelta(minutes=15),  # 10-min gap
        base + pd.Timedelta(minutes=20),
    ]
    df = pd.DataFrame({"datetime": times, "ocb_mlat": [70.0, 71.0, 73.0, 74.0]})
    out, _ = add_lagged_columns(
        df, ["ocb_mlat"], lag_minutes=[5], gap_minutes=0, cadence_minutes=2,
    )
    # Row at t=15: 5-min lag should look at t=10 -> not present within 2-min tol -> NaN
    # Row at t=20: 5-min lag -> t=15 (exact) -> 73.0
    assert np.isnan(out.loc[2, "ocb_mlat_lag_5min"])
    assert out.loc[3, "ocb_mlat_lag_5min"] == 73.0


def test_clean_lag_name_strips_redundant_prefix():
    df = _uniform_frame()
    out, added = add_lagged_columns(
        df, ["ocb_mlat"], lag_minutes=[5], prefix="prev_",
    )
    assert "prev_mlat_lag_5min" in added
    assert "prev_ocb_mlat_lag_5min" not in added
