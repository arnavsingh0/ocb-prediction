#!/bin/bash
#SBATCH --job-name=ocb-train
#SBATCH --output=slurm_logs/train_%A_%a.out
#SBATCH --error=slurm_logs/train_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-5

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

# Map SLURM array task ID to dataset name
DATASETS=(dayside_north dayside_south nightside_north nightside_south global_north global_south)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}

# TASK is passed via --export when submitting (regression or classification)
TASK=${TASK:-both}

echo "[$(date)] Training ${DATASET} (task=${TASK}, gpu=true)"
python -m scripts.train --dataset "${DATASET}" --task "${TASK}" --gpu --config configs/default.yaml
echo "[$(date)] Training complete for ${DATASET}."
