# Diagnostics

Small CSVs used by the thesis diagnostics (noise floor, |MLat| range, SHAP family shares).

- `ocb_lat_range.csv` — per-sector OCB |MLat| extrema and percentiles (`scripts/diagnose_ocb_lat_range.py`)
- `feature_family_shap_shares.csv` — SHAP mass by feature family
- `correlation_matrix_dayside_north_train.csv` — Pearson correlations on the dayside_north train split
- `ocb_noise_floor.csv` — within-bin |MLat| scatter vs Bz, V, SYM/H (`scripts/plot_ocb_noise_floor.py`)
- `hemisphere_offset_test.csv` — UT vs MLT sampling check (`scripts/diagnostics/hemisphere_offset_test.py`)
