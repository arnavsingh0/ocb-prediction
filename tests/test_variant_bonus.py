"""Variant-bonus math + figure smoke tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ocb.visualization.variant_bonus import (
    STORM_BUCKETS,
    bootstrap_bonus_from_predictions,
    compute_storm_bonus,
    plot_variant_bonus_waterfall,
)


def _make_perf_df(rmse_sw: float, rmse_aux: float, rmse_both: float) -> pd.DataFrame:
    rows = []
    for sector in ("dayside_north", "nightside_north"):
        for model in ("Ridge", "XGBoost"):
            rows.extend([
                {"sector": sector, "variant": "SW", "model": model, "RMSE": rmse_sw},
                {"sector": sector, "variant": "AUX", "model": model, "RMSE": rmse_aux},
                {"sector": sector, "variant": "SW+AUX", "model": model, "RMSE": rmse_both},
            ])
    return pd.DataFrame(rows)


def test_plot_variant_bonus_waterfall_creates_summary_with_expected_columns() -> None:
    ar_df = _make_perf_df(4.2, 4.1, 4.0)
    b2i_df = _make_perf_df(4.6, 4.9, 4.5)
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "fig.png"
        summary = plot_variant_bonus_waterfall(
            baseline_df=pd.DataFrame(),
            ar_df=ar_df,
            b2i_df=b2i_df,
            output_path=out_path,
            n_bootstrap=50,
        )
        assert not summary.empty
        assert {"variant", "sector", "model", "bonus_abs", "bonus_rel", "ci_lo", "ci_hi"}.issubset(summary.columns)
        # AR bonus should be ~0.2 (4.2 - 4.0), b2i ~0.1 (4.6 - 4.5)
        ar_bonus = float(summary.loc[summary["variant"] == "AR-OCB", "bonus_abs"].mean())
        b2i_bonus = float(summary.loc[summary["variant"] == "b2i-prior", "bonus_abs"].mean())
        assert abs(ar_bonus - 0.2) < 1e-6
        assert abs(b2i_bonus - 0.1) < 1e-6
        assert out_path.exists()
        assert out_path.with_suffix(".pdf").exists()


def test_bootstrap_bonus_from_predictions_returns_finite_ci() -> None:
    rng = np.random.default_rng(42)
    n = 400
    actual = rng.normal(0, 1, n)
    base_pred = actual + rng.normal(0, 2, n)
    aug_pred = actual + rng.normal(0, 1, n)
    lo, hi = bootstrap_bonus_from_predictions(
        actual, base_pred, actual, aug_pred, n_bootstrap=200, block_size=20,
    )
    assert np.isfinite(lo)
    assert np.isfinite(hi)
    assert lo <= hi


def test_compute_storm_bonus_handles_missing_data_gracefully() -> None:
    # No SYM/H column -> should return empty frame
    variant_frames = {
        "AR-OCB": {
            ("dayside_north", "Ridge", "SW"): pd.DataFrame({"actual": [1.0], "predicted": [0.5]}),
            ("dayside_north", "Ridge", "SW+AUX"): pd.DataFrame({"actual": [1.0], "predicted": [0.6]}),
        },
    }
    out = compute_storm_bonus(variant_frames)
    assert out.empty


def test_compute_storm_bonus_with_sym_h() -> None:
    rng = np.random.default_rng(3)
    n = 300
    sym_h = rng.normal(-25, 15, n)
    base_df = pd.DataFrame({
        "actual": rng.normal(75, 3, n),
        "predicted": rng.normal(75, 3, n),
        "SYM/H_INDEX_nT": sym_h,
    })
    aug_df = pd.DataFrame({
        "actual": base_df["actual"].values,
        "predicted": base_df["actual"].values + rng.normal(0, 1, n),
        "SYM/H_INDEX_nT": sym_h,
    })
    variant_frames = {
        "AR-OCB": {
            ("dayside_north", "Ridge", "SW"): base_df,
            ("dayside_north", "Ridge", "SW+AUX"): aug_df,
        },
    }
    out = compute_storm_bonus(variant_frames)
    assert not out.empty
    assert set(out["storm_class"].unique()).issubset(set(STORM_BUCKETS.keys()))
    # augmented RMSE should on average be smaller (smaller injected noise)
    assert out["bonus_abs"].mean() > 0
