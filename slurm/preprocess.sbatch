#!/bin/bash
#SBATCH --job-name=ocb-preprocess
#SBATCH --output=slurm_logs/preprocess_%j.out
#SBATCH --error=slurm_logs/preprocess_%j.err
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

echo "[$(date)] Starting preprocessing..."
python -m scripts.preprocess --config configs/default.yaml
echo "[$(date)] Preprocessing complete."
