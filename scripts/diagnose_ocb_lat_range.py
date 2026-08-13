"""Section 0 numerical audit for the thesis revision pass.

Reads only the processed CSVs under ``data/processed/`` and the SHAP /
correlation artifacts under ``outputs/results/``. Writes:

* ``outputs/diagnostics/ocb_lat_range.csv`` --- overall and SymH-stratified
  percentiles of OCB magnetic latitude, per sector.
* ``outputs/diagnostics/feature_family_shap_shares.csv`` --- aggregated
  feature-family SHAP shares from ``feature_importance.csv``.
* ``outputs/diagnostics/correlation_matrix_dayside_north_train.csv`` ---
  Pearson correlation matrix on the OMNI core fields plus ``dFMP_dt``,
  evaluated on the dayside_north training split (used in section 3.3).

Print-only summary lines describe the date range of the full processed
corpus per sector, so the audit can verify the 1983--2012 claim.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "outputs" / "results"
DIAGNOSTICS_DIR = REPO_ROOT / "outputs" / "diagnostics"

SECTORS = (
    "dayside_north",
    "dayside_south",
    "nightside_north",
    "nightside_south",
    "global_north",
    "global_south",
)


def load_sector(sector: str) -> pd.DataFrame:
    parts = []
    for split in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{split}_{sector}.csv"
        df = pd.read_csv(path, low_memory=False)
        df["__split__"] = split
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["datetime"] = pd.to_datetime(out["datetime"], format="mixed")
    return out


def ocb_lat_range_report() -> pd.DataFrame:
    rows = []
    for sector in SECTORS:
        df = load_sector(sector)
        abs_lat = df["ocb_mlat"].abs()
        sym = df.get("SYM/H_INDEX_nT")

        def pct(series: pd.Series, q: float) -> float:
            arr = series.dropna().to_numpy()
            return float(np.percentile(arr, q)) if len(arr) else float("nan")

        row: Dict[str, float] = {
            "sector": sector,
            "n_total": int(len(df)),
            "abs_min": float(abs_lat.min()),
            "abs_max": float(abs_lat.max()),
            "abs_p01": pct(abs_lat, 1),
            "abs_p05": pct(abs_lat, 5),
            "abs_median": pct(abs_lat, 50),
            "abs_p95": pct(abs_lat, 95),
            "abs_p99": pct(abs_lat, 99),
        }
        if sym is not None:
            quiet = abs_lat[sym > -20]
            moderate = abs_lat[(sym <= -20) & (sym > -50)]
            strong = abs_lat[(sym <= -50) & (sym > -100)]
            severe = abs_lat[sym <= -100]
            row.update(
                {
                    "n_quiet": int(quiet.dropna().shape[0]),
                    "quiet_median": pct(quiet, 50),
                    "quiet_p05": pct(quiet, 5),
                    "quiet_p95": pct(quiet, 95),
                    "n_moderate": int(moderate.dropna().shape[0]),
                    "moderate_median": pct(moderate, 50),
                    "n_strong": int(strong.dropna().shape[0]),
                    "strong_median": pct(strong, 50),
                    "n_severe": int(severe.dropna().shape[0]),
                    "severe_median": pct(severe, 50),
                    "severe_p05": pct(severe, 5),
                    "severe_p95": pct(severe, 95),
                }
            )
        rows.append(row)
        dmin, dmax = df["datetime"].min(), df["datetime"].max()
        print(
            f"[date-range] {sector}: rows={len(df):,}  "
            f"datetime range = {dmin.date()} .. {dmax.date()}"
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(DIAGNOSTICS_DIR / "ocb_lat_range.csv", index=False)
    print(f"\n[ok] wrote {DIAGNOSTICS_DIR / 'ocb_lat_range.csv'}")
    print(df_out.to_string(index=False))
    return df_out


# Mapping of OMNI feature names -> family used in Table 5.5 of the thesis.
SHAP_FAMILY = {
    # Solar-wind drivers
    "TIMESHIFT_seconds": "solar_wind",
    "solar_wind_lead_minutes": "solar_wind",
    "MAG_AVG_B-VECTOR_nT": "solar_wind",
    "BX__GSE_nT": "solar_wind",
    "BY__GSM_nT": "solar_wind",
    "BZ__GSM_nT": "solar_wind",
    "FLOW_SPEED__GSE_km/s": "solar_wind",
    "VX_VELOCITY__GSE_km/s": "solar_wind",
    "VY_VELOCITY__GSE_km/s": "solar_wind",
    "VZ_VELOCITY__GSE_km/s": "solar_wind",
    "PROTON_DENSITY_n/cc": "solar_wind",
    "FLOW_PRESSURE_nPa": "solar_wind",
    "Newell_Coupling": "solar_wind",
    "IMF_clock_angle_rad": "solar_wind",
    "IMF_clock_sin": "solar_wind",
    "IMF_clock_cos": "solar_wind",
    "Akasofu_epsilon": "solar_wind",
    "dFMP_dt": "solar_wind",
    "Newell_60min_mean": "solar_wind",
    "epsilon_60min_mean": "solar_wind",
    # Geomagnetic indices
    "5-M_AE_nT": "geomag_index",
    "5-M_AL-INDEX_nT": "geomag_index",
    "SYM/H_INDEX_nT": "geomag_index",
    "5-M_PC(N)-INDEX_": "geomag_index",
    "symH_60min_mean": "geomag_index",
    # Cyclical time
    "UT_sin": "cyclical_time",
    "UT_cos": "cyclical_time",
    "DOY_sin": "cyclical_time",
    "DOY_cos": "cyclical_time",
}


def classify_feature(name: str) -> str:
    """Look up family, handling lagged variants by prefix-match."""
    if name in SHAP_FAMILY:
        return SHAP_FAMILY[name]
    # Strip _lag_Xmin suffix
    for base in SHAP_FAMILY:
        if name.startswith(base + "_lag_"):
            return SHAP_FAMILY[base]
    return "unknown"


def shap_family_report() -> pd.DataFrame:
    feat_imp = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    feat_imp["family"] = feat_imp["feature"].map(classify_feature)
    unknown = feat_imp[feat_imp["family"] == "unknown"]["feature"].unique()
    if len(unknown):
        print(f"[warn] {len(unknown)} unclassified features: {list(unknown)[:8]} ...")

    out_rows = []
    for sector, sub in feat_imp.groupby("sector"):
        total = sub["shap_mean_abs"].sum()
        family_share = sub.groupby("family")["shap_mean_abs"].sum() / total
        out_rows.append({"sector": sector, **family_share.to_dict()})
    df_out = pd.DataFrame(out_rows).fillna(0.0)
    # Order columns consistently
    cols = ["sector", "solar_wind", "geomag_index", "cyclical_time"]
    if "unknown" in df_out.columns:
        cols.append("unknown")
    df_out = df_out[cols]
    df_out["solar_wind_plus_index"] = df_out["solar_wind"] + df_out["geomag_index"]
    df_out.to_csv(DIAGNOSTICS_DIR / "feature_family_shap_shares.csv", index=False)
    print(f"\n[ok] wrote {DIAGNOSTICS_DIR / 'feature_family_shap_shares.csv'}")
    print(df_out.round(3).to_string(index=False))
    return df_out


CORR_FEATURES = [
    "MAG_AVG_B-VECTOR_nT",
    "BX__GSE_nT",
    "BY__GSM_nT",
    "BZ__GSM_nT",
    "FLOW_SPEED__GSE_km/s",
    "VX_VELOCITY__GSE_km/s",
    "VY_VELOCITY__GSE_km/s",
    "VZ_VELOCITY__GSE_km/s",
    "PROTON_DENSITY_n/cc",
    "FLOW_PRESSURE_nPa",
    "5-M_AE_nT",
    "5-M_AL-INDEX_nT",
    "SYM/H_INDEX_nT",
    "5-M_PC(N)-INDEX_",
    "dFMP_dt",
]


def correlation_report() -> None:
    df = pd.read_csv(PROCESSED_DIR / "train_dayside_north.csv", low_memory=False)
    present = [c for c in CORR_FEATURES if c in df.columns]
    corr = df[present].corr(method="pearson")
    corr.to_csv(DIAGNOSTICS_DIR / "correlation_matrix_dayside_north_train.csv")

    # Flag pairs above |r|>0.5 for the audit
    flat = corr.abs().where(np.triu(np.ones_like(corr, dtype=bool), k=1)).stack().sort_values(ascending=False)
    strong = flat[flat > 0.5]
    print(f"\n[corr] {DIAGNOSTICS_DIR / 'correlation_matrix_dayside_north_train.csv'}")
    print("[corr] pairs with |r|>0.5 (dayside_north train split):")
    for (a, b), r in strong.items():
        sign = "+" if corr.loc[a, b] > 0 else "-"
        print(f"  |r|={r:.3f}  {sign}  {a}  <->  {b}")


def main() -> int:
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("OCB MLat range report")
    print("=" * 70)
    ocb_lat_range_report()
    print("\n" + "=" * 70)
    print("Feature-family SHAP shares")
    print("=" * 70)
    shap_family_report()
    print("\n" + "=" * 70)
    print("Correlation matrix (dayside_north train)")
    print("=" * 70)
    correlation_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
