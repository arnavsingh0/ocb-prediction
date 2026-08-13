"""Pick the audience-guess samples for slide S8 (GUESS THE OCB).

Selects three held-out test rows — one quiet, one moderate, one storm — and
prints them as ready-to-paste content for Slide 8's driver strip.  Also calls
the same quantile model the live demo uses so the presenter knows exactly
what the model would say (the audience guess is compared to both the model
prediction and the DMSP ground truth).

Usage:
    cd defense/polls
    PYTHONPATH=../.. ../.venv/bin/python pick_sample.py            # all three regimes
    PYTHONPATH=../.. ../.venv/bin/python pick_sample.py --sector dayside_north

The output is committed-out — re-run this any time you want a fresh draw.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFENSE = HERE.parent
ROOT = DEFENSE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEFENSE / "demo"))

import numpy as np
import pandas as pd

from app import predict, render_polar   # reuse demo predictor
from app import EPS_BY_SECTOR


REGIMES = {
    "quiet":    {"ae_max": 100, "bz_min": -1.0},
    "moderate": {"ae_min": 250, "ae_max": 600, "bz_max": -2.0},
    "strong":   {"ae_min": 700, "bz_max": -6.0},
}


def _filter(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    if "ae_min" in rules: mask &= df["5-M_AE_nT"] >= rules["ae_min"]
    if "ae_max" in rules: mask &= df["5-M_AE_nT"] <= rules["ae_max"]
    if "bz_min" in rules: mask &= df["BZ__GSM_nT"] >= rules["bz_min"]
    if "bz_max" in rules: mask &= df["BZ__GSM_nT"] <= rules["bz_max"]
    return df[mask]


def pick(sector: str, seed: int = 7):
    csv = ROOT / "data" / "processed" / f"test_{sector}.csv"
    df = pd.read_csv(csv)
    rng = np.random.default_rng(seed)
    out = {}
    for regime, rules in REGIMES.items():
        subset = _filter(df, rules)
        if subset.empty:
            print(f"  ⚠  no rows matching regime={regime} in {sector}")
            continue
        idx = rng.integers(0, len(subset))
        row = subset.iloc[int(idx)]
        drivers = {
            "Bz":   float(row["BZ__GSM_nT"]),
            "By":   float(row.get("BY__GSM_nT", 0.0)),
            "Vsw":  float(row["FLOW_SPEED__GSE_km/s"]),
            "AE":   float(row["5-M_AE_nT"]),
            "SymH": float(row["SYM/H_INDEX_nT"]),
            "MLT":  float(row["ocb_mlt"]),
        }
        truth = float(row["ocb_mlat"])
        try:
            pred = predict(sector, drivers)
        except Exception as exc:  # noqa: BLE001
            pred = {"p10": None, "p50": None, "p90": None,
                    "epsilon": EPS_BY_SECTOR.get(sector, 0.5),
                    "error": str(exc)}
        out[regime] = {
            "datetime": str(row["datetime"]),
            "drivers": drivers,
            "ground_truth_mlat": truth,
            "model": pred,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector", default="dayside_north")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--all-sectors", action="store_true")
    args = ap.parse_args()

    sectors = (list(EPS_BY_SECTOR.keys())
               if args.all_sectors else [args.sector])

    big = {}
    for sec in sectors:
        print(f"\n=== {sec.upper()} (seed={args.seed}) ===")
        rows = pick(sec, seed=args.seed)
        big[sec] = rows
        for regime, info in rows.items():
            print(f"\n  · {regime.upper()}  @  {info['datetime']}")
            print(f"    drivers   :  Bz={info['drivers']['Bz']:+5.1f} nT   "
                  f"By={info['drivers']['By']:+5.1f} nT   "
                  f"Vsw={info['drivers']['Vsw']:5.0f} km/s   "
                  f"AE={info['drivers']['AE']:5.0f} nT   "
                  f"SymH={info['drivers']['SymH']:+6.0f} nT   "
                  f"MLT={info['drivers']['MLT']:5.2f} h")
            p = info['model']
            if p.get('p50') is None:
                print(f"    model     :  (no model) — {p.get('error', 'n/a')}")
            else:
                print(f"    model p50 :  {p['p50']:+6.2f}° MLat  "
                      f"·  80 % ring [{p['p10']:+6.2f}, {p['p90']:+6.2f}]")
            print(f"    GROUND TRUTH:  {info['ground_truth_mlat']:+6.2f}° MLat   (DMSP)")
            err_model = (abs(p['p50'] - info['ground_truth_mlat'])
                         if p.get('p50') is not None else None)
            if err_model is not None:
                print(f"    model error :  {err_model:5.2f}° (RMSE expectation ≈ 2.5°)")

    # also save JSON for the presenter's notes
    out_path = HERE / "samples.json"
    out_path.write_text(json.dumps(big, indent=2))
    print(f"\n  → wrote {out_path}")


if __name__ == "__main__":
    main()
