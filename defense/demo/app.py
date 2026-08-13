"""Live calibrated-OCB operational demo (Flask).

Exposes six headline drivers as sliders. Each update recomputes a calibrated
80 % OCB ring using the same quantile-XGBoost + split-conformal pipeline from
the thesis and re-renders a polar plot in roughly 100 ms.

Run locally:
    cd defense/demo
    PYTHONPATH=../.. ../.venv/bin/python app.py
    open http://localhost:5000

On room Wi‑Fi, bind all interfaces:
    HOST=0.0.0.0 PORT=5000 PYTHONPATH=../.. ../.venv/bin/python app.py

Architecture:

  POST /predict { Bz, By, Vsw, AE, SymH, MLT, sector } →
       { p10, p50, p90, fallback_used }

  GET /polar.png?Bz=...   →   PNG of the polar ring (server-rendered)

If the real quantile model cannot be loaded (e.g. on a presentation laptop
without xgboost), the app falls back to a closed-form Newell-only baseline so
the demo never blanks during the talk.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# repo-relative imports so we can unpickle QuantileBundle
HERE = Path(__file__).resolve().parent
DEFENSE = HERE.parent
ROOT = DEFENSE.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file


# ---------------------------------------------------------------------------
# Palette — ops-console style (matches templates/index.html)
# ---------------------------------------------------------------------------
BG = "#060d18"
BODY = "#e8eef4"
SECONDARY = "#6b8fad"
BLUE = "#4db8ff"
BAND = "#7eb8e8"


# ---------------------------------------------------------------------------
# Per-sector ε shifts from the thesis (split-conformal calibration table)
# ---------------------------------------------------------------------------
EPS_BY_SECTOR = {
    "dayside_north":   0.186,
    "dayside_south":   0.376,
    "global_north":    0.229,
    "global_south":    0.169,
    "nightside_north": 0.850,
    "nightside_south": 0.369,
}


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    sector: str
    bundle: Any                         # QuantileBundle or None
    transformer: Any                    # sklearn Pipeline or None
    feature_columns: List[str]
    epsilon: float
    fallback_only: bool                 # True when no real model was found


def _load_sector_model(sector: str) -> LoadedModel:
    path = ROOT / "outputs" / "models" / f"quantile_{sector}.pkl"
    eps = EPS_BY_SECTOR.get(sector, 0.5)
    try:
        import joblib
        obj = joblib.load(path)
        bundle = obj["bundle"]
        transformer = obj["transformer"]
        feature_columns = list(obj["feature_columns"])
        logger.info("Loaded quantile model: %s (%d features, ε=%.3f°)",
                    sector, len(feature_columns), eps)
        return LoadedModel(sector=sector, bundle=bundle, transformer=transformer,
                           feature_columns=feature_columns, epsilon=eps,
                           fallback_only=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load %s: %s — using Newell-only fallback",
                       path, exc)
        return LoadedModel(sector=sector, bundle=None, transformer=None,
                           feature_columns=[], epsilon=eps, fallback_only=True)


# Lazy cache of per-sector models
_MODELS: Dict[str, LoadedModel] = {}


def model_for(sector: str) -> LoadedModel:
    if sector not in _MODELS:
        _MODELS[sector] = _load_sector_model(sector)
    return _MODELS[sector]


# ---------------------------------------------------------------------------
# Driver-to-feature-vector mapping
# ---------------------------------------------------------------------------
def _newell_coupling(bz: float, by: float, vsw: float) -> float:
    """Newell merging coupling function:  v^{4/3} * Bt^{2/3} * sin^{8/3}(θ/2)."""
    bt = math.hypot(bz, by)
    theta = math.atan2(by, max(bz, 1e-6))  # clock angle, 0 = +Z
    half = math.fabs(theta) / 2.0
    return (vsw ** (4.0 / 3.0)) * (bt ** (2.0 / 3.0)) * (math.sin(half) ** (8.0 / 3.0))


def _make_feature_vector(drivers: Dict[str, float],
                          feature_columns: List[str]) -> np.ndarray:
    """Map exposed drivers + steady-state assumptions onto the 79-D feature
    vector the trained model expects."""
    bz = float(drivers.get("Bz", -3.0))
    by = float(drivers.get("By", 0.0))
    vsw = float(drivers.get("Vsw", 420.0))
    ae = float(drivers.get("AE", 200.0))
    symh = float(drivers.get("SymH", -10.0))
    mlt = float(drivers.get("MLT", 12.0))
    proton_density = 5.0
    flow_pressure = 1.6726e-6 * proton_density * (vsw ** 2)  # nPa scaling
    bt = math.hypot(bz, by)

    newell = _newell_coupling(bz, by, vsw)
    clock_angle = math.atan2(by, bz) if (bz != 0 or by != 0) else 0.0
    epsilon = (vsw * 1e3) * (bt * 1e-9) ** 2 * math.sin(clock_angle / 2.0) ** 4
    # convert MLT (hours) → UT-like cyclical encoding
    ut_rad = (mlt / 24.0) * 2 * math.pi

    defaults = {
        "TIMESHIFT_seconds":         0.0,
        "MAG_AVG_B-VECTOR_nT":       bt,
        "BX__GSE_nT":                0.0,
        "BY__GSM_nT":                by,
        "BZ__GSM_nT":                bz,
        "FLOW_SPEED__GSE_km/s":      vsw,
        "VX_VELOCITY__GSE_km/s":     -vsw,
        "VY_VELOCITY__GSE_km/s":     0.0,
        "VZ_VELOCITY__GSE_km/s":     0.0,
        "PROTON_DENSITY_n/cc":       proton_density,
        "FLOW_PRESSURE_nPa":         flow_pressure,
        "5-M_AE_nT":                 ae,
        "5-M_AL-INDEX_nT":           -ae * 0.6,
        "SYM/H_INDEX_nT":            symh,
        "5-M_PC(N)-INDEX_":          1.5 + ae / 1000.0,
        "Newell_Coupling":           newell,
        "IMF_clock_angle_rad":       clock_angle,
        "IMF_clock_sin":             math.sin(clock_angle),
        "IMF_clock_cos":             math.cos(clock_angle),
        "Akasofu_epsilon":           epsilon,
        "dFMP_dt":                   0.0,
        "Newell_60min_mean":         newell,
        "symH_60min_mean":           symh,
        "epsilon_60min_mean":        epsilon,
        "solar_wind_lead_minutes":   25.0,
        "UT_sin":                    math.sin(ut_rad),
        "UT_cos":                    math.cos(ut_rad),
        "DOY_sin":                   0.0,
        "DOY_cos":                   1.0,
    }
    # all `_lag_*` features take the current value (steady-state assumption)
    lag_seed = {
        "Newell_Coupling": newell,
        "5-M_AE_nT": ae,
        "SYM/H_INDEX_nT": symh,
        "BZ__GSM_nT": bz,
        "FLOW_PRESSURE_nPa": flow_pressure,
    }
    for base, val in lag_seed.items():
        for lag in (5, 10, 15, 20, 25, 30, 45, 60, 90, 120):
            defaults[f"{base}_lag_{lag}min"] = val

    vec = np.array([defaults.get(c, 0.0) for c in feature_columns],
                   dtype=np.float64).reshape(1, -1)
    return vec


# ---------------------------------------------------------------------------
# Fallback predictor — pure-Newell linear baseline
# ---------------------------------------------------------------------------
NEWELL_FALLBACK = {
    # rough coefficients per sector (intercept, slope) so the demo never dies
    "dayside_north":   (76.0, -1.6e-3),
    "dayside_south":   (-76.0, +1.6e-3),
    "global_north":    (75.0, -1.4e-3),
    "global_south":    (-75.0, +1.4e-3),
    "nightside_north": (74.0, -1.2e-3),
    "nightside_south": (-74.0, +1.2e-3),
}


def _fallback_predict(sector: str, drivers: Dict[str, float],
                      epsilon: float) -> Tuple[float, float, float]:
    intercept, slope = NEWELL_FALLBACK.get(sector, (75.0, -1.5e-3))
    bz = float(drivers.get("Bz", -3.0))
    by = float(drivers.get("By", 0.0))
    vsw = float(drivers.get("Vsw", 420.0))
    ae = float(drivers.get("AE", 200.0))
    newell = _newell_coupling(bz, by, vsw)
    p50 = intercept + slope * newell - 0.005 * ae
    # widen by epsilon plus a heuristic 80% half-width of 3°
    half = 3.0 + epsilon
    return p50 - half, p50, p50 + half


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------
def predict(sector: str, drivers: Dict[str, float]) -> Dict[str, Any]:
    model = model_for(sector)

    if model.fallback_only:
        p10, p50, p90 = _fallback_predict(sector, drivers, model.epsilon)
        return {"p10": float(p10), "p50": float(p50), "p90": float(p90),
                "epsilon": model.epsilon, "fallback": True,
                "newell": _newell_coupling(drivers["Bz"], drivers["By"], drivers["Vsw"])}

    import pandas as pd
    x = _make_feature_vector(drivers, model.feature_columns)
    x_df = pd.DataFrame(x, columns=model.feature_columns)
    x_scaled = model.transformer.transform(x_df)
    preds = model.bundle.predict(x_scaled)
    if isinstance(preds, np.ndarray):
        preds = np.asarray(preds).reshape(-1, 3)
    p10, p50, p90 = float(preds[0, 0]), float(preds[0, 1]), float(preds[0, 2])
    # split-conformal ε-shift
    p10 -= model.epsilon
    p90 += model.epsilon
    return {"p10": p10, "p50": p50, "p90": p90,
            "epsilon": model.epsilon, "fallback": False,
            "newell": _newell_coupling(drivers["Bz"], drivers["By"], drivers["Vsw"])}


# ---------------------------------------------------------------------------
# Polar plot renderer
# ---------------------------------------------------------------------------
def render_polar(prediction: Dict[str, float], sector: str,
                 mlt_deg_focus: Optional[float] = None) -> bytes:
    fig = plt.figure(figsize=(7, 7), dpi=140)
    fig.patch.set_facecolor(BG)
    ax = fig.add_subplot(111, projection="polar")
    ax.set_facecolor(BG)

    # Northern hemisphere: MLat displayed as colatitude (0 at pole, 30 at the
    # 60° latitude ring). For S-sectors flip sign.
    sign = 1 if "north" in sector else -1
    p10, p50, p90 = prediction["p10"], prediction["p50"], prediction["p90"]
    col_p10 = 90 - abs(p10)
    col_p50 = 90 - abs(p50)
    col_p90 = 90 - abs(p90)

    theta = np.linspace(0, 2 * np.pi, 361)
    # Show full ring assuming MLT independence at the headline level; in the
    # real product we'd use the per-MLT model. Audience reads "boundary
    # latitude is here ± uncertainty."
    ax.fill_between(theta, col_p10, col_p90, color=BAND, alpha=0.28,
                    linewidth=0)
    ax.plot(theta, np.full_like(theta, col_p50), color=BLUE, lw=2.2,
            label=f"OCB · {abs(p50):.2f}°")
    ax.plot(theta, np.full_like(theta, col_p10), color=BLUE, lw=0.8, alpha=0.7)
    ax.plot(theta, np.full_like(theta, col_p90), color=BLUE, lw=0.8, alpha=0.7)

    ax.set_ylim(0, 50)
    ax.set_yticks([10, 20, 30, 40])
    ax.set_yticklabels([f"{90-y:d}°" for y in [10, 20, 30, 40]],
                       color=SECONDARY, fontsize=8)
    ax.set_xticks(np.linspace(0, 2 * np.pi, 8, endpoint=False))
    ax.set_xticklabels(["00", "03", "06", "09", "12", "15", "18", "21"],
                       color=SECONDARY, fontsize=9)
    ax.grid(color=SECONDARY, alpha=0.25, linewidth=0.5)
    ax.spines["polar"].set_color(SECONDARY)
    ax.set_theta_zero_location("S")  # midnight at the bottom of the dial
    ax.set_theta_direction(-1)        # MLT increases counter-clockwise

    title = (f"{sector.replace('_', ' ').title()}"
             f"   ·   80 % conformal coverage   ·   ε = {prediction['epsilon']:.2f}°")
    if prediction.get("fallback"):
        title += "    (FALLBACK)"
    ax.set_title(title, color=BODY, fontsize=11, pad=18)

    legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12),
                       facecolor=BG, edgecolor=SECONDARY, labelcolor=BODY,
                       fontsize=10)
    for text in legend.get_texts():
        text.set_color(BODY)

    buf = io.BytesIO()
    fig.savefig(buf, facecolor=BG, edgecolor=BG, bbox_inches="tight",
                pad_inches=0.15, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__, template_folder=str(HERE / "templates"),
            static_folder=str(HERE / "static"))


@app.route("/")
def index():
    return render_template("index.html",
                           sectors=list(EPS_BY_SECTOR.keys()))


@app.route("/predict")
def api_predict():
    sector = request.args.get("sector", "dayside_north")
    drivers = {
        "Bz":    float(request.args.get("Bz",   -3.0)),
        "By":    float(request.args.get("By",    0.0)),
        "Vsw":   float(request.args.get("Vsw", 420.0)),
        "AE":    float(request.args.get("AE",  200.0)),
        "SymH":  float(request.args.get("SymH", -10.0)),
        "MLT":   float(request.args.get("MLT",  12.0)),
    }
    out = predict(sector, drivers)
    out["drivers"] = drivers
    out["sector"] = sector
    return jsonify(out)


@app.route("/polar.png")
def api_polar():
    sector = request.args.get("sector", "dayside_north")
    drivers = {
        "Bz":    float(request.args.get("Bz",   -3.0)),
        "By":    float(request.args.get("By",    0.0)),
        "Vsw":   float(request.args.get("Vsw", 420.0)),
        "AE":    float(request.args.get("AE",  200.0)),
        "SymH":  float(request.args.get("SymH", -10.0)),
        "MLT":   float(request.args.get("MLT",  12.0)),
    }
    out = predict(sector, drivers)
    png = render_polar(out, sector)
    return send_file(io.BytesIO(png), mimetype="image/png")


@app.route("/healthz")
def healthz():
    sector = "dayside_north"
    m = model_for(sector)
    return jsonify({"ok": True, "sector": sector,
                    "fallback": m.fallback_only,
                    "feature_count": len(m.feature_columns),
                    "epsilon": m.epsilon})


# ---------------------------------------------------------------------------
# Preset scenarios for the offline / Reveal.js fallback
# ---------------------------------------------------------------------------
PRESETS = {
    "quiet":    {"Bz": +2.0, "By":  0.0, "Vsw": 360.0, "AE":  50.0, "SymH":   0.0, "MLT": 12.0},
    "moderate": {"Bz": -4.0, "By":  2.0, "Vsw": 450.0, "AE": 350.0, "SymH": -30.0, "MLT": 12.0},
    "strong":   {"Bz":-12.0, "By":  3.0, "Vsw": 620.0, "AE": 900.0, "SymH": -120.0, "MLT": 12.0},
}


@app.route("/preset/<name>")
def api_preset(name: str):
    sector = request.args.get("sector", "dayside_north")
    drivers = PRESETS.get(name, PRESETS["moderate"]).copy()
    out = predict(sector, drivers)
    out["drivers"] = drivers
    out["sector"] = sector
    out["preset"] = name
    return jsonify(out)


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)s  %(message)s")
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    # warm the model so the first slider move is fast
    model_for("dayside_north")
    print(f"OCB LIVE DEMO on http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
