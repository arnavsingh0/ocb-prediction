#!/bin/bash
# Fast training wave: Ridge / Lasso / RF / XGBoost via GridSearch + RandomSearch.
# Uses configs/fast.yaml (smaller grids, bootstrap=200, cv=3). Each array task
# writes per-dataset sharded CSVs so parallel tasks never stomp on each other.
#
# Dartmouth Discovery gpuq: partition max 5-00:00:00, max 4 concurrent GPU jobs
# (%4) respects the free-tier-style CPU/RAM envelope (4 x 8 CPUs / 4 x 48G RAM).
#SBATCH --job-name=ocb-train-fast
#SBATCH --output=slurm_logs/train_fast_%A_%a.out
#SBATCH --error=slurm_logs/train_fast_%A_%a.err
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-5%4

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

DATASETS=(dayside_north dayside_south nightside_north nightside_south global_north global_south)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
TASK=${TASK:-both}
CONFIG=${CONFIG:-configs/fast.yaml}

echo "[$(date)] [train_fast] ${DATASET} task=${TASK} config=${CONFIG}"
python -m scripts.train --dataset "${DATASET}" --task "${TASK}" --gpu --only fast --config "${CONFIG}"
echo "[$(date)] [train_fast] ${DATASET} complete."
