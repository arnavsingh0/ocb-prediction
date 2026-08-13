"""Publication-quality figure generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


def apply_publication_style(style_path: Optional[Path] = None) -> None:
    if style_path is None:
        candidate = Path(__file__).resolve().parents[2] / "configs" / "publication.mplstyle"
        style_path = candidate if candidate.exists() else None
    if style_path is not None and style_path.exists():
        plt.style.use(str(style_path))
    sns.set_theme(style="ticks", context="paper", font_scale=1.2)


def save_current_figure(output_path: Path, dpi: int = 300) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")


def _breusch_pagan_pvalue(predicted: np.ndarray, residuals: np.ndarray) -> float:
    """Lightweight Breusch-Pagan test for heteroscedasticity.

    Regresses squared residuals on the predicted value and returns the
    chi-square p-value of the regression. Small p-value ⇒ heteroscedastic.
    """
    try:
        x = np.asarray(predicted, dtype=float)
        r2 = np.asarray(residuals, dtype=float) ** 2
        mask = np.isfinite(x) & np.isfinite(r2)
        if mask.sum() < 10:
            return float("nan")
        x = x[mask]
        r2 = r2[mask]
        X = np.column_stack([np.ones_like(x), x])
        beta, *_ = np.linalg.lstsq(X, r2, rcond=None)
        yhat = X @ beta
        ss_res = float(np.sum((r2 - yhat) ** 2))
        ss_tot = float(np.sum((r2 - r2.mean()) ** 2))
        if ss_tot <= 0:
            return float("nan")
        r_squared = 1.0 - ss_res / ss_tot
        lm_stat = len(r2) * r_squared
        # 1 degree of freedom (predicted is scalar).
        from math import erfc, sqrt
        # chi2(1) survival function = erfc(sqrt(x/2))
        return float(erfc(sqrt(max(lm_stat, 0.0) / 2.0)))
    except Exception:
        return float("nan")


def plot_regression_diagnostics(output_path: Path, prediction_df: pd.DataFrame, title: str) -> None:
    residuals = (prediction_df["actual"] - prediction_df["predicted"]).to_numpy()
    bp_p = _breusch_pagan_pvalue(prediction_df["predicted"].to_numpy(), residuals)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    full_title = title
    if np.isfinite(bp_p):
        full_title += f" — Breusch-Pagan p={bp_p:.3g}"
    fig.suptitle(full_title)
    axes[0, 0].scatter(prediction_df["predicted"], residuals, alpha=0.2, s=1)
    axes[0, 0].axhline(0.0, color="red", linestyle="--")
    axes[0, 0].set(title="Residuals vs Predicted", xlabel="Predicted", ylabel="Residual")
    axes[0, 1].scatter(prediction_df["datetime"], residuals, alpha=0.2, s=1)
    axes[0, 1].axhline(0.0, color="red", linestyle="--")
    axes[0, 1].set_title("Residuals vs Time")
    axes[0, 1].tick_params(axis="x", rotation=45)
    axes[0, 2].scatter(prediction_df["actual"], prediction_df["predicted"], alpha=0.2, s=1)
    lo, hi = prediction_df["actual"].min(), prediction_df["actual"].max()
    axes[0, 2].plot([lo, hi], [lo, hi], linestyle="--", color="black")
    axes[0, 2].set(title="Predicted vs Actual", xlabel="Actual", ylabel="Predicted")
    sns.histplot(residuals, kde=True, ax=axes[1, 0])
    axes[1, 0].set_title("Residual Histogram")
    # QQ-normal plot
    sorted_res = np.sort(residuals[np.isfinite(residuals)])
    n = len(sorted_res)
    if n > 1:
        probs = (np.arange(1, n + 1) - 0.5) / n
        # inverse CDF of standard normal via sqrt(2)*erfinv(2p-1)
        from scipy.special import erfinv  # type: ignore
        theoretical = np.sqrt(2) * erfinv(2 * probs - 1)
        axes[1, 1].scatter(theoretical, sorted_res, s=2, alpha=0.35)
        lo, hi = theoretical.min(), theoretical.max()
        slope = np.std(sorted_res) if np.std(sorted_res) > 0 else 1.0
        axes[1, 1].plot([lo, hi], [lo * slope, hi * slope], color="red", linestyle="--")
    axes[1, 1].set(title="QQ-normal (residuals)", xlabel="Theoretical quantile", ylabel="Sample quantile")
    # |Residual| vs |Predicted| for a quick heteroscedasticity visual
    axes[1, 2].scatter(np.abs(prediction_df["predicted"]), np.abs(residuals), alpha=0.2, s=1)
    axes[1, 2].set(title="|Residual| vs |Predicted|", xlabel="|Predicted|", ylabel="|Residual|")
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


def plot_confusion_matrix(
    output_path: Path,
    confusion: np.ndarray,
    title: str,
    threshold_deg: Optional[float] = None,
    class_names: Optional[list] = None,
) -> None:
    """Confusion matrix heat map.

    If ``threshold_deg`` is supplied, surfaces the |MLat| boundary used to
    binarise the target so the reader can connect the matrix to the physical
    boundary. ``class_names`` overrides the default Predicted/Actual axis
    tick labels.
    """
    fig, ax = plt.subplots(figsize=(6, 5.5))
    sns.heatmap(
        confusion, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names if class_names else "auto",
        yticklabels=class_names if class_names else "auto",
        ax=ax,
    )
    full_title = title
    if threshold_deg is not None and np.isfinite(threshold_deg):
        full_title += f"\nbinary threshold = {threshold_deg:.2f}\u00b0 |MLat|"
    ax.set_title(full_title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)
