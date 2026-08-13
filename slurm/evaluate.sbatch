#!/bin/bash
# CPU-heavy (SHAP, permutation importance, RF n_jobs=-1); README ~30+20 min + compile.
#SBATCH --job-name=ocb-evaluate
#SBATCH --output=slurm_logs/evaluate_%j.out
#SBATCH --error=slurm_logs/evaluate_%j.err
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=06:00:00

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

echo "[$(date)] Running evaluation pipeline..."
python -m scripts.evaluate --config configs/default.yaml

echo "[$(date)] Running lag sensitivity study..."
python -m scripts.lag_study --config configs/default.yaml

echo "[$(date)] Compiling results..."
python -m scripts.compile_results

echo "[$(date)] All evaluation complete."
