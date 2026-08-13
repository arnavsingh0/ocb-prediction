#!/bin/bash
# AR-OCB (autoregressive past-OCB) model variant.
#SBATCH --job-name=ocb-train-ar
#SBATCH --output=slurm_logs/train_ar_%A_%a.out
#SBATCH --error=slurm_logs/train_ar_%A_%a.err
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
CONFIG=${CONFIG:-configs/fast.yaml}

echo "[$(date)] [train_ar] ${DATASET} config=${CONFIG}"
python -m scripts.train_ar_ocb --dataset "${DATASET}" --gpu --config "${CONFIG}"
echo "[$(date)] [train_ar] ${DATASET} complete."
