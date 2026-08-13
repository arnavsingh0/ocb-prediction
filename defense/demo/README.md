# OCB Operational Demo

Standalone web UI for the calibrated OCB predictor — styled like a space-weather
ops console, not a defense-slide embed. Two implementations ship here; use
whichever the venue supports.

```
demo/
├── app.py                      ← Flask (preferred — live sliders)
├── templates/index.html        ← operational dashboard UI
├── build_offline_cache.py      ← pre-renders the offline fallback
├── reveal/
│   ├── index.html              ← offline fallback (static HTML, 9 presets)
│   └── cache/                  ← pre-rendered PNGs + predictions.json
└── README.md
```

## Quick start (live Flask)

From the repo root:

```bash
cd ocb-prediction/defense/demo
PYTHONPATH=../.. ../.venv/bin/python app.py
```

Then open **http://127.0.0.1:5000** (default `HOST=127.0.0.1`, `PORT=5000`).

### Expose on local network (phone / projector QR)

```bash
cd ocb-prediction/defense/demo
HOST=0.0.0.0 PORT=5000 PYTHONPATH=../.. ../.venv/bin/python app.py
# e.g. http://10.0.0.42:5000 from another device on the same Wi‑Fi
```

Six sliders (`Bz`, `By`, `Vsw`, `AE`, `SymH`, `MLT`) drive a calibrated 80%
OCB ring rendered server-side in ~150 ms per update. Each change GETs
`/predict` and refreshes `/polar.png`.

The app loads the trained quantile-XGBoost from
`outputs/models/quantile_{sector}.pkl` plus per-sector ε from split-conformal
calibration. If the model cannot load (missing xgboost, etc.) it falls back to
a Newell-only baseline so the UI never blanks.

| Control | Notes |
|---------|--------|
| Scenario presets | QUIET / MODERATE / STRONG STORM |
| Sector | Dropdown — six hemispheric sectors (lazy-loaded pickles) |
| Status | Top bar: NOMINAL vs FALLBACK; footer shows latency |

### Health check

```bash
curl http://127.0.0.1:5000/healthz
# {"ok": true, "fallback": false, "feature_count": 79, ...}
```

## Offline mode (no Python)

If the machine cannot run Flask/xgboost, open the static page in a browser:

```bash
# from defense/demo — any simple static server, or file:// if cache/ is present
python -m http.server 8080 --directory reveal
# → http://127.0.0.1:8080/
```

Or open `reveal/index.html` directly after building the cache.

Refresh cache after retraining:

```bash
cd defense/demo
PYTHONPATH=../.. ../.venv/bin/python build_offline_cache.py
```

Writes `reveal/cache/{sector}__{preset}.png` and `reveal/cache/predictions.json`.

## Defense deck integration (optional)

Slide 27 can still link to the demo via QR (`defense/build/qr.py`). Edit the
demo URL there and re-run `python -m defense.build.qr` when using room Wi‑Fi.

## Pre-flight checks

| Check | Command | Pass |
|-------|---------|------|
| Model loads | `curl http://127.0.0.1:5000/healthz` | `fallback: false` |
| Slider works | `curl 'http://127.0.0.1:5000/predict?Bz=-12&AE=900&sector=dayside_north'` | strong-storm OCB ≈ 69° |
| Polar renders | `curl -I 'http://127.0.0.1:5000/polar.png?sector=dayside_north'` | `image/png` |
| Offline cache | `ls reveal/cache/` | 9 PNGs + `predictions.json` |
