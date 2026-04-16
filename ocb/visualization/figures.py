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


def plot_regression_diagnostics(output_path: Path, prediction_df: pd.DataFrame, title: str) -> None:
    residuals = prediction_df["actual"] - prediction_df["predicted"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(title)
    axes[0, 0].scatter(prediction_df["predicted"], residuals, alpha=0.2, s=1)
    axes[0, 0].axhline(0.0, color="red", linestyle="--")
    axes[0, 0].set(title="Residuals vs Predicted", xlabel="Predicted", ylabel="Residual")
    axes[0, 1].scatter(prediction_df["datetime"], residuals, alpha=0.2, s=1)
    axes[0, 1].axhline(0.0, color="red", linestyle="--")
    axes[0, 1].set_title("Residuals vs Time")
    axes[0, 1].tick_params(axis="x", rotation=45)
    axes[1, 0].scatter(prediction_df["actual"], prediction_df["predicted"], alpha=0.2, s=1)
    lo, hi = prediction_df["actual"].min(), prediction_df["actual"].max()
    axes[1, 0].plot([lo, hi], [lo, hi], linestyle="--", color="black")
    axes[1, 0].set(title="Predicted vs Actual", xlabel="Actual", ylabel="Predicted")
    sns.histplot(residuals, kde=True, ax=axes[1, 1])
    axes[1, 1].set_title("Residual Histogram")
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close(fig)


def plot_confusion_matrix(output_path: Path, confusion: np.ndarray, title: str) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    save_current_figure(output_path)
    plt.close()
