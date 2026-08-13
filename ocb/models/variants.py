"""Shared helpers for the AR-OCB and b2i-prior model variants.

Both variants fit Ridge / RandomForest / XGBoost on three feature sets:

* ``SW`` — solar-wind / index features (current behaviour of the main pipeline).
* ``AUX`` — auxiliary lagged columns only (OCB lags for AR, b2i lags for b2i).
* ``SW+AUX`` — union of the two.

All functions share the same temporal split / blocked-CV layout as the main
pipeline via :func:`ocb.models.train.load_dataset_bundle`.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone

from ocb import REGRESSION_TARGET, get_numeric_feature_columns
from ocb.data.loading import prepare_feature_matrices
from ocb.data.splits import build_blocked_time_series_folds
from ocb.evaluation.metrics import regression_metrics
from ocb.evaluation.overfitting import overfit_table
from ocb.models.registry import regression_model_specs
from ocb.models.train import load_dataset_bundle, run_search, save_prediction_csv, _split_cfg_from

logger = logging.getLogger(__name__)


OMNI_CADENCE_MINUTES = 5


# ---------------------------------------------------------------------------
# Lagged column construction with causal gap
# ---------------------------------------------------------------------------


def _clean_lag_name(prefix: str, src: str, lag: int) -> str:
    """Produce a tidy lagged-column name without redundant prefixes.

    Stripping ``ocb_`` from the source when ``prefix`` already implies it
    avoids ugly names like ``prev_ocb_ocb_mlat_lag_30min``.
    """
    base = src
    if prefix and base.startswith("ocb_"):
        base = base[len("ocb_"):]
    elif prefix and base.startswith("b2i_"):
        base = base[len("b2i_"):]
    return f"{prefix}{base}_lag_{int(lag)}min"


def add_lagged_columns(
    df: pd.DataFrame,
    source_columns: Sequence[str],
    lag_minutes: Sequence[int],
    gap_minutes: int = 0,
    time_col: str = "datetime",
    cadence_minutes: Optional[int] = None,
    prefix: str = "",
) -> Tuple[pd.DataFrame, List[str]]:
    """Add causal lagged copies of ``source_columns`` aligned by timestamp.

    A lag of ``N`` minutes at time ``t`` is the value at ``t - (N + gap)``.
    Uses :func:`pandas.merge_asof` against a time-shifted copy so the lookup
    is correct on irregularly-sampled data (SSUSI passes are far from a
    uniform 5-minute cadence).

    When ``cadence_minutes`` is ``None`` the tolerance is auto-derived from
    the data: we use the 90th-percentile inter-sample gap so that SSUSI
    sectors with ~25 min median cadence still match almost every row, while
    OMNI-style 5-min cadence stays tight. A floor of ``OMNI_CADENCE_MINUTES``
    keeps very dense data conservative.
    """
    if time_col not in df.columns:
        raise ValueError(f"Time column '{time_col}' missing from dataframe")
    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out[time_col]):
        out[time_col] = pd.to_datetime(out[time_col], format="mixed")
    if out[time_col].dt.tz is not None:
        out[time_col] = out[time_col].dt.tz_localize(None)
    out = out.sort_values(time_col).reset_index(drop=True)
    if cadence_minutes is None:
        diffs = out[time_col].diff().dropna()
        if len(diffs) > 0:
            p90_min = diffs.quantile(0.9).total_seconds() / 60.0
            cadence_minutes = max(OMNI_CADENCE_MINUTES, int(np.ceil(p90_min)))
        else:
            cadence_minutes = OMNI_CADENCE_MINUTES
    tol = pd.Timedelta(minutes=max(1, cadence_minutes))
    added: List[str] = []
    for src in source_columns:
        if src not in out.columns:
            logger.warning("add_lagged_columns: source column '%s' missing.", src)
            continue
        for lag in lag_minutes:
            new_col = _clean_lag_name(prefix, src, int(lag))
            shift_delta = pd.Timedelta(minutes=int(lag) + int(gap_minutes))
            shifted = pd.DataFrame({
                time_col: out[time_col] + shift_delta,
                new_col: out[src].to_numpy(),
            }).sort_values(time_col).reset_index(drop=True)
            shifted = shifted.dropna(subset=[time_col]).drop_duplicates(subset=[time_col])
            joined = pd.merge_asof(
                out.sort_values(time_col),
                shifted,
                on=time_col,
                direction="backward",
                tolerance=tol,
            )
            out[new_col] = joined[new_col].to_numpy()
            added.append(new_col)
    return out, added


# ---------------------------------------------------------------------------
# Feature-set construction
# ---------------------------------------------------------------------------


def build_sw_feature_columns(
    bundle_df: pd.DataFrame,
    exclude: Optional[Sequence[str]] = None,
) -> List[str]:
    """Solar-wind feature columns, with extra ``exclude`` removed.

    For the b2i variant we must drop the contemporaneous ``b2i_*`` columns
    or the SW ablation silently sees the very signal we are trying to lag.
    """
    extra = set(exclude or [])
    return [c for c in get_numeric_feature_columns(bundle_df) if c not in extra]


def build_variant_feature_sets(
    full_df: pd.DataFrame,
    aux_columns: Sequence[str],
    sw_columns: Sequence[str],
) -> Dict[str, List[str]]:
    sw = [c for c in sw_columns if c in full_df.columns]
    aux = [c for c in aux_columns if c in full_df.columns]
    return {
        "SW": list(sw),
        "AUX": list(aux),
        "SW+AUX": list(sw) + [c for c in aux if c not in sw],
    }


# ---------------------------------------------------------------------------
# Variant trainer
# ---------------------------------------------------------------------------


def train_variant(
    base_dir: Path,
    dataset_name: str,
    variant_label: str,
    source_columns: Sequence[str],
    output_prefix: str,
    lag_minutes: Sequence[int],
    gap_minutes: int,
    use_gpu: bool = False,
    config: Optional[Dict[str, Any]] = None,
    rename_aux_as: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Fit SW / AUX / SW+AUX ablations for a single sector.

    ``output_prefix`` picks the filename family (``ar_ocb`` or ``b2i_prior``).
    ``source_columns`` are the columns to lag — for AR this is
    ``[ocb_mlat]``; for b2i it is ``[b2i_mag_lat, b2i_mlt]``.
    ``rename_aux_as`` is an optional prefix so AR lagged columns do not clash
    with the regression target (e.g. ``prev_ocb_``).
    """
    cfg = config or {}
    bundle = load_dataset_bundle(base_dir, dataset_name, config=cfg)
    if bundle.full_df.empty:
        logger.warning("%s: empty bundle, skipping variant %s", dataset_name, variant_label)
        return {}

    prefix = rename_aux_as or ""
    lagged_full, aux_cols = add_lagged_columns(
        bundle.full_df,
        source_columns=source_columns,
        lag_minutes=lag_minutes,
        gap_minutes=gap_minutes,
        prefix=prefix,
    )
    if not aux_cols:
        logger.warning("%s/%s: no auxiliary lag columns produced, skipping.",
                       dataset_name, variant_label)
        return {}

    # Re-slice into train/val/test using the original temporal split windows.
    from ocb.data.splits import apply_temporal_split, default_temporal_split_config
    split_cfg = default_temporal_split_config()
    split_indices = apply_temporal_split(lagged_full, split_cfg)
    train_df = lagged_full.iloc[split_indices["train_idx"]].reset_index(drop=True)
    val_df = lagged_full.iloc[split_indices["val_idx"]].reset_index(drop=True)
    test_df = lagged_full.iloc[split_indices["test_idx"]].reset_index(drop=True)

    # Drop rows missing any aux column (first few rows after shift).
    combined_aux_mask = train_df[aux_cols].notna().all(axis=1)
    train_df = train_df.loc[combined_aux_mask].reset_index(drop=True)
    combined_aux_mask = val_df[aux_cols].notna().all(axis=1)
    val_df = val_df.loc[combined_aux_mask].reset_index(drop=True)
    combined_aux_mask = test_df[aux_cols].notna().all(axis=1)
    test_df = test_df.loc[combined_aux_mask].reset_index(drop=True)

    min_samples = int((cfg.get(variant_label, {}) or {}).get("min_samples_per_sector", 500))
    if min(len(train_df), len(test_df)) < min_samples:
        logger.warning("%s/%s: insufficient rows after lag filter (train=%d, test=%d); skipping.",
                       dataset_name, variant_label, len(train_df), len(test_df))
        return {}

    # CV folds were built against the *original* train_df length. After the lag
    # filter trimmed rows, the original fold indices reference rows that no
    # longer exist (-> IndexError inside sklearn search). Rebuild here.
    cv_splits, gap_hours = _split_cfg_from(cfg)
    cv_folds = build_blocked_time_series_folds(
        train_df,
        train_idx=np.arange(len(train_df)),
        gap_hours=gap_hours,
        n_splits=cv_splits,
    )

    # Build SW feature set with the variant's source columns excluded so the
    # SW ablation cannot peek at the contemporaneous AUX signal. (The general
    # aux-boundary exclusion in get_numeric_feature_columns already keeps
    # b1..b6 out, but exclude= belt-and-braces for the lagged/renamed source
    # column itself.)
    sw_columns = build_sw_feature_columns(bundle.full_df, exclude=source_columns)
    feature_sets = build_variant_feature_sets(train_df, aux_cols, sw_columns)

    out_results_dir = base_dir / "outputs" / "results"
    out_models_dir = base_dir / "outputs" / "models"
    out_results_dir.mkdir(parents=True, exist_ok=True)
    out_models_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    lag_rows: List[Dict[str, Any]] = []
    overfit_rows: List[Dict[str, Any]] = []
    hp_registry: Dict[str, Any] = {dataset_name: {}}
    xgb_n_iter = int((cfg.get("search", {}) or {}).get("xgb_n_iter", 4))

    y_train = train_df[REGRESSION_TARGET].to_numpy()
    y_val = val_df[REGRESSION_TARGET].to_numpy()
    y_test = test_df[REGRESSION_TARGET].to_numpy()
    if len(y_test) == 0:
        logger.warning("%s/%s: no test rows, skipping.", dataset_name, variant_label)
        return {}
    clim_pred = np.full(len(y_test), y_train.mean())

    for variant, feat_cols in feature_sets.items():
        if len(feat_cols) == 0:
            logger.info("%s/%s/%s: no features, skipping.", dataset_name, variant_label, variant)
            continue
        prepared = prepare_feature_matrices(train_df, val_df, test_df, feat_cols)
        for mn, estimator, grid, sk in regression_model_specs(use_gpu=use_gpu, config=cfg):
            est_for_search = clone(estimator)
            search = run_search(
                est_for_search, grid, sk, cv_folds,
                "neg_root_mean_squared_error", prepared.x_train, y_train,
                n_iter=xgb_n_iter if mn == "XGBoost" else max(4, xgb_n_iter),
            )
            best = search.best_estimator_
            hp_registry[dataset_name].setdefault(variant, {})[mn] = search.best_params_
            preds = best.predict(prepared.x_test)
            metrics = regression_metrics(y_test, preds, climatology_prediction=clim_pred)
            row = {
                "sector": dataset_name,
                "variant": variant,
                "model": mn,
                "feature_count": len(feat_cols),
                **metrics,
                "best_params": json.dumps(search.best_params_, default=str),
            }
            all_rows.append(row)
            save_prediction_csv(
                out_results_dir / f"{output_prefix}_predictions_{dataset_name}_{variant}_{mn}.csv",
                test_df["datetime"], y_test, preds,
            )
            with open(out_models_dir / f"{output_prefix}_{variant}_{mn.lower()}_{dataset_name}.pkl", "wb") as f:
                pickle.dump(best, f)
            of = overfit_table(best, prepared.x_train, y_train,
                               prepared.x_val, y_val, prepared.x_test, y_test)
            overfit_rows.append({
                "sector": dataset_name,
                "variant": variant,
                "model": mn,
                **of,
            })

            # Per-lag evaluation: train a freshly cloned estimator on single-lag ablations of AUX.
            if variant == "AUX":
                for lag in lag_minutes:
                    single_cols = [c for c in feat_cols if c.endswith(f"_lag_{int(lag)}min")]
                    if not single_cols:
                        continue
                    single_prep = prepare_feature_matrices(train_df, val_df, test_df, single_cols)
                    single_est = clone(estimator)
                    single_search = run_search(
                        single_est, grid, sk, cv_folds,
                        "neg_root_mean_squared_error", single_prep.x_train, y_train,
                        n_iter=xgb_n_iter if mn == "XGBoost" else max(4, xgb_n_iter),
                    )
                    single_preds = single_search.best_estimator_.predict(single_prep.x_test)
                    single_metrics = regression_metrics(y_test, single_preds, climatology_prediction=clim_pred)
                    lag_rows.append({
                        "sector": dataset_name,
                        "variant": variant,
                        "model": mn,
                        "lag_minutes": int(lag),
                        **single_metrics,
                    })

    perf_df = pd.DataFrame(all_rows)
    lag_df = pd.DataFrame(lag_rows)
    overfit_df = pd.DataFrame(overfit_rows)
    perf_df.to_csv(out_results_dir / f"{output_prefix}_performance_{dataset_name}.csv", index=False)
    if not lag_df.empty:
        lag_df.to_csv(out_results_dir / f"{output_prefix}_lag_sweep_{dataset_name}.csv", index=False)
    if not overfit_df.empty:
        overfit_df.to_csv(
            out_results_dir / f"{output_prefix}_overfit_diagnostics_{dataset_name}.csv",
            index=False,
        )
    with open(base_dir / "configs" / f"{output_prefix}_hyperparameters_{dataset_name}.json", "w") as f:
        json.dump(hp_registry, f, indent=2, default=str)
    return {"performance": perf_df, "lag_sweep": lag_df, "overfit": overfit_df}
