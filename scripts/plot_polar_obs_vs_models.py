"""Polar panel: observed vs. model-predicted OCB by storm class.

Produces a Feng-inspired 3 x N polar panel where rows correspond to the
three storm classes (quiet / moderate / strong, binned by SYM/H) and
columns correspond to the leading regression models (typically
``NewellOnly``, ``XGBoost``, ``MonotoneXGB``, ``Stack`` and, when
available, ``PIML_ECPC``). Each panel shows the observed and
predicted OCB magnetic colatitude (90 - |MLat|) against MLT. The
observed points are scattered in grey, predicted points in a model-
specific colour, with the storm-class mean boundary line overlaid.

Uses the northern-hemisphere global sector by default to get the full
MLT coverage in a single panel. If a sector argument is provided the
script will honour it.

Output:
    outputs/figures/thesis/fig_polar_obs_vs_models.{pdf,png}

Input:
    outputs/results/regression_predictions_{sector}_{model}.csv
    data/processed/{sector}.csv   (for SYM/H and MLT lookup)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "outputs" / "results"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIG_DIR = REPO_ROOT / "outputs" / "figures" / "thesis"
STYLE_PATH = REPO_ROOT / "configs" / "thesis.mplstyle"

OUT_STEM = FIG_DIR / "fig_polar_obs_vs_models"

CANDIDATE_MODELS: List[str] = ["NewellOnly", "XGBoost", "MonotoneXGB", "Stack", "PIML_ECPC"]

STORM_BINS: Dict[str, tuple] = {
    "quiet": (-20, np.inf),
    "moderate": (-50, -20),
    "strong": (-np.inf, -50),
}


def _load_processed(sector: str) -> pd.DataFrame:
    """Load the processed DMSP/OMNI bundle for a sector.

    Historically a single ``{sector}.csv`` existed; the current pipeline
    splits it into ``{train,val,test}_{sector}.csv``. Prefer the test
    partition (that is where predictions live); fall back to the legacy
    monolithic file if that is what is present.
    """
    candidates = [
        PROCESSED_DIR / f"test_{sector}.csv",
        PROCESSED_DIR / f"{sector}.csv",
    ]
    for fp in candidates:
        if fp.exists():
            df = pd.read_csv(fp)
            df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
            return df
    return pd.DataFrame()


def _load_predictions(sector: str, model: str) -> pd.DataFrame:
    fp = RESULTS_DIR / f"regression_predictions_{sector}_{model}.csv"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    return df


def _classify_storm(symh: pd.Series) -> pd.Series:
    labels = pd.Series(index=symh.index, dtype=object)
    labels[:] = "quiet"
    labels[symh <= -20] = "moderate"
    labels[symh <= -50] = "strong"
    return labels


def _polar_axes(ax: plt.Axes) -> None:
    ax.set_theta_zero_location("S")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 30)
    ax.set_rticks([10, 20, 30])
    ax.set_rlabel_position(135)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sector", default="global_north")
    parser.add_argument(
        "--models", nargs="*", default=None,
        help="Restrict to these model names; default picks the first up-to-5 that exist.",
    )
    args = parser.parse_args()

    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    processed = _load_processed(args.sector)
    if processed.empty or "ocb_mlt" not in processed.columns or "SYM/H_INDEX_nT" not in processed.columns:
        print(f"[plot_polar_obs_vs_models] Missing processed data for {args.sector}.")
        return

    driver = (
        processed[["datetime", "ocb_mlt", "SYM/H_INDEX_nT"]]
        .dropna()
        .drop_duplicates("datetime")
        .sort_values("datetime")
    )

    # Choose models.
    if args.models:
        models = list(args.models)
    else:
        models = [m for m in CANDIDATE_MODELS
                  if (RESULTS_DIR / f"regression_predictions_{args.sector}_{m}.csv").exists()]
        models = models[:5]
    if not models:
        print(f"[plot_polar_obs_vs_models] No eligible predictions for {args.sector}.")
        return

    # Merge predictions + driver -> storm class.
    per_model: Dict[str, pd.DataFrame] = {}
    for m in models:
        preds = _load_predictions(args.sector, m)
        if preds.empty:
            continue
        merged = pd.merge_asof(
            preds.sort_values("datetime"), driver,
            on="datetime", direction="nearest",
            tolerance=pd.Timedelta("10min"),
        ).dropna(subset=["ocb_mlt", "SYM/H_INDEX_nT", "actual", "predicted"])
        merged["storm_class"] = _classify_storm(merged["SYM/H_INDEX_nT"])
        per_model[m] = merged
    if not per_model:
        print(f"[plot_polar_obs_vs_models] No mergeable predictions for {args.sector}.")
        return

    classes = ["quiet", "moderate", "strong"]
    n_rows, n_cols = len(classes), len(per_model)
    fig = plt.figure(figsize=(3.2 * n_cols, 3.2 * n_rows))

    model_colors = dict(zip(per_model.keys(), plt.cm.tab10.colors))

    for r, cls in enumerate(classes):
        for c, (m, df) in enumerate(per_model.items()):
            ax = fig.add_subplot(n_rows, n_cols, r * n_cols + c + 1, projection="polar")
            _polar_axes(ax)
            sub = df[df["storm_class"] == cls]
            if sub.empty:
                ax.set_title(f"{m}\n{cls}\n(n=0)", fontsize=9)
                continue
            theta = (sub["ocb_mlt"].to_numpy() / 24.0) * 2 * np.pi
            # Magnetic colatitude (deg from pole). Clamp to 30 deg for
            # readability; real boundaries rarely push below 60 deg MLat.
            r_obs = np.clip(90.0 - np.abs(sub["actual"].to_numpy()), 0, 30)
            r_pred = np.clip(90.0 - np.abs(sub["predicted"].to_numpy()), 0, 30)
            ax.scatter(theta, r_obs, s=2, alpha=0.25, color="grey", label="obs")
            ax.scatter(theta, r_pred, s=2, alpha=0.35, color=model_colors[m], label=m)
            # Binned mean over 24 MLT bins for the model.
            bins = np.linspace(0, 2 * np.pi, 25)
            idx = np.digitize(theta, bins) - 1
            means = np.full(24, np.nan)
            for k in range(24):
                if np.any(idx == k):
                    means[k] = np.nanmean(r_pred[idx == k])
            centers = 0.5 * (bins[:-1] + bins[1:])
            ax.plot(np.append(centers, centers[0]),
                    np.append(means, means[0]),
                    color=model_colors[m], lw=1.5)
            ax.set_title(f"{m}\n{cls} (n={len(sub)})", fontsize=9)

    fig.suptitle(
        f"Observed vs.\\ model-predicted OCB colatitude by storm class "
        f"({args.sector.replace('_', ' ')})",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".png"), bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"[plot_polar_obs_vs_models] wrote {OUT_STEM}.pdf / .png")


if __name__ == "__main__":
    main()
