# OCB Prediction

**Machine learning prediction of the magnetospheric open-closed boundary (OCB) location from upstream solar wind drivers.**

Companion code for: *Singh, A. (2026). Predicting the Open-Closed Boundary Using Machine Learning: A Comparison of Regression and Classification Approaches. Dartmouth College Senior Thesis.*

---

## Overview

The open-closed boundary (OCB) separates regions of open and closed magnetic field lines in Earth's magnetosphere. Accurate real-time prediction of the OCB location is critical for space weather forecasting. This repository implements a rigorous ML pipeline that:

- Merges OCB observations (DMSP SSUSI / IMAGE FUV) with upstream solar wind data (NASA OMNI 5-min)
- Applies **causal** temporal alignment (solar wind precedes magnetospheric response)
- Trains regression and classification models with **temporal train/val/test splits** (no data leakage)
- Evaluates against physics-based baselines (persistence, climatology, Newell coupling function)
- Reports publication-grade metrics with bootstrap confidence intervals

## Quick Start

The OMNI CSV is stored with [Git LFS](https://git-lfs.com/). Install it once, then clone:

```bash
git lfs install
git clone https://github.com/arnavsingh0/ocb-prediction.git
cd ocb-prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest tests/ -v
```

Raw OCB/OMNI files are already in `data/raw/`. Summary tables live in `outputs/results/`, and the thesis figures in `outputs/figures/thesis/`. That is enough to read the numbers, compile `thesis.tex`, and start a paper draft without retraining.

To regenerate processed splits (~5 min) or retrain models (hours; GPU recommended):

```bash
make data          # data/processed/
make train-fast    # Ridge / Lasso / RF / XGBoost
make compile
```

`slurm/` is a Dartmouth Discovery example. On any other machine or cluster, use `make` (or the `python -m scripts.*` entry points) after activating your own environment.

## Repository Structure

```
ocb-prediction/
├── ocb/                    # Core Python package
│   ├── data/               # Data loading, processing, temporal splits
│   ├── models/             # Baselines, model registry, training loop
│   ├── evaluation/         # Metrics, calibration, diagnostics, importance
│   └── visualization/      # Publication figures and tables
├── scripts/                # CLI entry points
│   ├── preprocess.py       # python -m scripts.preprocess
│   ├── train.py            # python -m scripts.train --dataset X --task Y [--gpu]
│   ├── evaluate.py         # python -m scripts.evaluate
│   ├── lag_study.py        # python -m scripts.lag_study
│   └── compile_results.py  # python -m scripts.compile_results
├── slurm/                  # Dartmouth Discovery HPC job scripts
├── configs/                # Experiment configuration (YAML)
├── tests/                  # Unit tests (pytest)
├── data/raw/               # OMNI + OCB crossing files (in git; OMNI via LFS)
└── outputs/
    ├── results/            # Published tables (prediction CSVs omitted)
    └── figures/thesis/     # Thesis figures
```

## Data

Shipped in `data/raw/` (OMNI via Git LFS; run `git lfs pull` if the CSV is a tiny pointer file):

| File | Description | Source |
|------|-------------|--------|
| `OMNI_HRO_5MIN_2996238.csv` | 5-min resolution solar wind parameters | [NASA CDAWeb](https://cdaweb.gsfc.nasa.gov/) |
| `nightside/n_YYYY.txt` | Nightside OCB locations by year | DMSP SSUSI |
| `nightside2/n_YYYY.txt` | Additional nightside OCB (7-col format) | DMSP SSUSI |
| `dayside/d_YYYY.txt` | Dayside OCB locations by year | IMAGE FUV |

Processed train/val/test splits and the ~11 GB trained-model directory are **not** in git. Rebuild splits with `make data`. Retrain with `make train-fast` or `make train`.

Headline metrics, bootstrap intervals, SHAP tables, and hyperparameter JSONs **are** in `outputs/results/` (prediction dumps are omitted). Thesis PDFs/PNGs are in `outputs/figures/thesis/`.

## Pipeline Stages

| Stage | Command | Description | HPC Time |
|-------|---------|-------------|----------|
| Preprocess | `make data` | Load, merge, feature engineer, split | ~5 min |
| Train | `make train` | Train all models on all datasets | ~2.5 hr (GPU) |
| Evaluate | `make evaluate` | Feature importance, ablation, calibration | ~30 min |
| Lag Study | `make lag` | Solar wind propagation lag sensitivity | ~20 min |
| Compile | `make compile` | Aggregate results into paper tables | ~1 min |

## Models

### Baselines
- **Persistence**: predict previous observation
- **Climatology**: predict training-set mean (regression) or majority class (classification)
- **Linear**: ordinary least squares / logistic regression
- **Newell-only**: linear model using only the Newell coupling function

### ML Models
- Ridge / Lasso regression
- Random Forest (regression + classification)
- XGBoost (with optional GPU acceleration)
- MLP (scikit-learn + Keras with Huber loss)

## Key Design Decisions

1. **Causal merge**: Solar wind data is aligned using `merge_asof(direction='backward')` with a configurable propagation lag (default 30 min), ensuring only upstream data is used for prediction.

2. **Temporal split**: Train (1983-2004), validation (2005-2007), test (2008-2012) with a 1-hour gap. No random shuffling — prevents temporal leakage.

3. **Blocked time-series CV**: Cross-validation folds respect temporal ordering within the training set.

4. **GPU acceleration**: XGBoost uses `tree_method='gpu_hist'` and Keras auto-detects GPU when `--gpu` flag is passed.

## HPC (optional)

`slurm/submit_all.sh` was written for Dartmouth Discovery (`gpuq` / `gpu_preempt`, site conda at `/optnfs/...`). `slurm/environment.sh` still uses that path when it exists, and otherwise expects an already-activated `ocb` env (override with `OCB_CONDA_ENV`).

On a different cluster, copy the `.sbatch` files and change partition names, or just run the Makefile targets in a GPU session.

## Tests

```bash
pytest tests/ -v
```

## Configuration

All experiment parameters live in `configs/default.yaml`. Key settings:

```yaml
random_seed: 42
data_processing:
  propagation_lag_minutes: 30
split_config:
  train_end: "2004-12-31 23:59:59"
  test_start: "2008-01-01"
```

## Citation

```bibtex
@thesis{singh2026ocb,
  title   = {Predicting the Open-Closed Boundary Using Machine Learning},
  author  = {Singh, Arnav},
  school  = {Dartmouth College},
  year    = {2026},
  type    = {Senior Thesis}
}
```

## License

MIT
