"""Split-conformal prediction for quantile regression.

Given out-of-sample predictions on the validation split, compute the
symmetric shift ``epsilon`` that restores nominal coverage by expanding
the lower/upper quantile interval until the validation coverage reaches the
nominal level. Applies the same shift to test predictions at inference time.

Reference: Vovk et al., *Algorithmic Learning in a Random World*, 2005;
Romano, Patterson, Candès, 2019, "Conformalized Quantile Regression".

We implement the symmetric variant because the dominant failure mode in the
current run is *under-coverage* on both sides — the p10 and p90 residuals
show a roughly symmetric miscoverage budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ConformalResult:
    epsilon: float
    nominal_alpha: float
    empirical_coverage_raw: float
    empirical_coverage_calibrated: float


def split_conformal_quantiles(
    val_pred_lo: np.ndarray,
    val_pred_hi: np.ndarray,
    val_actual: np.ndarray,
    alpha: float = 0.2,
) -> ConformalResult:
    """Compute the conformal shift for a symmetric central interval.

    Parameters
    ----------
    val_pred_lo, val_pred_hi
        Validation predictions for the lower and upper quantiles.
    val_actual
        Ground-truth values on the validation split.
    alpha
        Miscoverage target. ``alpha=0.2`` means we want a 80% central
        interval (lower=p10, upper=p90).

    Returns
    -------
    ConformalResult
        ``epsilon`` is the symmetric shift. Interval at predict time:

            lo_cal = lo - epsilon
            hi_cal = hi + epsilon
    """
    val_pred_lo = np.asarray(val_pred_lo, dtype=float)
    val_pred_hi = np.asarray(val_pred_hi, dtype=float)
    val_actual = np.asarray(val_actual, dtype=float)
    n = len(val_actual)
    if n == 0:
        return ConformalResult(0.0, alpha, float("nan"), float("nan"))

    raw_cover = float(np.mean((val_actual >= val_pred_lo) & (val_actual <= val_pred_hi)))

    # Non-conformity score: how far the actual sits outside the interval.
    # Negative values mean the point is inside.
    scores = np.maximum(val_pred_lo - val_actual, val_actual - val_pred_hi)
    # Finite-sample correction: use the ceil((n+1)(1-alpha)) order statistic.
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    epsilon = float(np.quantile(scores, q_level, method="higher"))
    # Conformal only inflates (never shrinks) the interval, so clip to >= 0.
    epsilon = max(epsilon, 0.0)

    cal_lo = val_pred_lo - epsilon
    cal_hi = val_pred_hi + epsilon
    cal_cover = float(np.mean((val_actual >= cal_lo) & (val_actual <= cal_hi)))
    return ConformalResult(
        epsilon=epsilon,
        nominal_alpha=float(alpha),
        empirical_coverage_raw=raw_cover,
        empirical_coverage_calibrated=cal_cover,
    )


def apply_conformal_shift(
    pred_lo: np.ndarray,
    pred_hi: np.ndarray,
    epsilon: float,
) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(pred_lo) - float(epsilon), np.asarray(pred_hi) + float(epsilon)


__all__ = [
    "ConformalResult",
    "apply_conformal_shift",
    "split_conformal_quantiles",
]
