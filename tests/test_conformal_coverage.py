"""Conformal quantile calibration reaches nominal coverage on toy data."""

from __future__ import annotations

import numpy as np

from ocb.models.conformal import apply_conformal_shift, split_conformal_quantiles


def test_conformal_shift_inflates_and_reaches_nominal_coverage() -> None:
    rng = np.random.default_rng(42)
    n = 500
    # True residual dist is wider than the model's quantile predictions:
    actual = rng.normal(0.0, 2.0, size=n)
    pred_lo = np.full(n, -1.0)
    pred_hi = np.full(n, 1.0)
    result = split_conformal_quantiles(pred_lo, pred_hi, actual, alpha=0.2)
    # Raw coverage should be substantially under-nominal.
    assert result.empirical_coverage_raw < 0.8
    # Calibrated coverage should meet or exceed the nominal 80%.
    assert result.empirical_coverage_calibrated >= 0.78
    # Epsilon must be non-negative.
    assert result.epsilon >= 0.0


def test_conformal_shift_zero_when_already_covered() -> None:
    rng = np.random.default_rng(1)
    n = 500
    actual = rng.normal(0.0, 0.5, size=n)
    pred_lo = np.full(n, -3.0)
    pred_hi = np.full(n, 3.0)
    result = split_conformal_quantiles(pred_lo, pred_hi, actual, alpha=0.2)
    assert result.empirical_coverage_raw >= 0.99
    assert result.epsilon == 0.0


def test_apply_conformal_shift_expands_interval() -> None:
    lo = np.array([0.0, 1.0, 2.0])
    hi = np.array([1.0, 2.0, 3.0])
    new_lo, new_hi = apply_conformal_shift(lo, hi, 0.5)
    np.testing.assert_allclose(new_lo, lo - 0.5)
    np.testing.assert_allclose(new_hi, hi + 0.5)
