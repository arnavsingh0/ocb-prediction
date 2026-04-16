"""Generate LaTeX and markdown tables from results."""

from __future__ import annotations

import pandas as pd


def results_to_latex(df: pd.DataFrame, caption: str = "Results", label: str = "tab:results") -> str:
    latex = df.to_latex(index=False, float_format="%.3f", caption=caption, label=label)
    return latex


def results_to_markdown(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")
