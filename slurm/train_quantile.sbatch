#!/bin/bash
# Quantile-regression OCB model (p10/p50/p90) per sector.
#SBATCH --job-name=ocb-train-quantile
#SBATCH --output=slurm_logs/train_quantile_%A_%a.out
#SBATCH --error=slurm_logs/train_quantile_%A_%a.err
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-5%4

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

DATASETS=(dayside_north dayside_south nightside_north nightside_south global_north global_south)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
CONFIG=${CONFIG:-configs/fast.yaml}

echo "[$(date)] [train_quantile] ${DATASET} config=${CONFIG}"
python -m scripts.train_quantile --dataset "${DATASET}" --gpu --config "${CONFIG}"
echo "[$(date)] [train_quantile] ${DATASET} complete."
