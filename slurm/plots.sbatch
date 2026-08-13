#!/bin/bash
# Thesis figure generation: MLT histograms, correlation matrix, polar density,
# storm-condition overlays. CPU-only; relies on merged result tables written
# by scripts/compile_results.
#SBATCH --job-name=ocb-plots
#SBATCH --output=slurm_logs/plots_%j.out
#SBATCH --error=slurm_logs/plots_%j.err
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

CONFIG=${CONFIG:-configs/default.yaml}

echo "[$(date)] Compiling merged result tables..."
python -m scripts.compile_results

echo "[$(date)] Generating thesis figures..."
python -m scripts.make_plots --config "${CONFIG}"

echo "[$(date)] Generating extra thesis-only diagnostic figures..."
python -m scripts.plot_sector_rmse_bar || echo "[warn] plot_sector_rmse_bar failed"
python -m scripts.plot_feature_importance || echo "[warn] plot_feature_importance failed"

echo "[$(date)] Generating physics-informed diagnostic figures..."
python -m scripts.plot_polar_obs_vs_models || echo "[warn] plot_polar_obs_vs_models skipped/failed"
python -m scripts.plot_mlat_vs_activity || echo "[warn] plot_mlat_vs_activity skipped/failed"
python -m scripts.plot_smoothness_diagnostic || echo "[warn] plot_smoothness_diagnostic skipped/failed"
python -m scripts.plot_piml_ablation || echo "[warn] plot_piml_ablation skipped/failed"

echo "[$(date)] Plot job complete."
