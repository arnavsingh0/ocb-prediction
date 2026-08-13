"""Verify ``build_sw_feature_columns`` excludes b2i columns when asked.

If the b2i source columns leak into the SW feature set, the SW ablation
silently sees the contemporaneous b2i value we are trying to lag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ocb.models.variants import build_sw_feature_columns


def _toy_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": pd.date_range("2010-01-01", periods=4, freq="5min"),
        "ocb_mlat": [70.0, 71.0, 72.0, 73.0],
        "ocb_mlt": [1.0, 2.0, 3.0, 4.0],
        "is_northern_hemisphere": [1, 1, 1, 1],
        "Newell_Coupling": [100.0, 110.0, 120.0, 130.0],
        "BZ__GSM_nT": [-1.0, -2.0, -3.0, -4.0],
        # Nightside SSUSI co-temporal boundaries.
        "b1_mag_lat": [55.0] * 4,
        "b2e_mag_lat": [56.0] * 4,
        "b2i_mag_lat": [60.0, 61.0, 62.0, 63.0],
        "b2i_mlt": [1.0, 2.0, 3.0, 4.0],
        "b3a_mag_lat": [62.0] * 4,
        "b3b_mag_lat": [63.0] * 4,
        "b5_mag_lat": [70.5] * 4,
        "b6_mag_lat": [71.0] * 4,
        # Dayside / global IMAGE FUV boundaries.
        "EQB_mlat": [62.0, 62.5, 63.0, 63.5],
        "EQB_mlt": [10.0, 11.0, 12.0, 13.0],
        "SUB_mlat": [55.0, 55.5, 56.0, 56.5],
        "sub_mlt": [9.0, 10.0, 11.0, 12.0],   # also test lowercase form
    })


def test_sw_feature_columns_default_excludes_all_aux_boundaries():
    """Aux boundary columns must NEVER appear in the SW feature set —
    they are co-temporal SSUSI / IMAGE FUV observations that leak the
    OCB target. Covers nightside (b*) and dayside/global (EQB/SUB)."""
    df = _toy_frame()
    sw = build_sw_feature_columns(df)
    leak_cols = [
        "b1_mag_lat", "b2e_mag_lat", "b2i_mag_lat", "b2i_mlt",
        "b3a_mag_lat", "b3b_mag_lat", "b5_mag_lat", "b6_mag_lat",
        "EQB_mlat", "EQB_mlt", "SUB_mlat", "sub_mlt",
    ]
    leaks = [c for c in leak_cols if c in sw]
    assert not leaks, f"leak: aux boundary cols in SW set: {leaks}"
    assert "Newell_Coupling" in sw
    assert "BZ__GSM_nT" in sw


def test_sw_feature_columns_excludes_extra_when_requested():
    df = _toy_frame()
    sw = build_sw_feature_columns(df, exclude=["Newell_Coupling"])
    assert "Newell_Coupling" not in sw
    assert "BZ__GSM_nT" in sw
