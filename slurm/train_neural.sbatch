#!/bin/bash
# Neural-network training wave: sklearn MLP + optional Keras Huber MLP. These
# benefit most from the GPU and are cheap to rerun, so they sit on their own
# array job. Uses configs/default.yaml so neural models keep the richer
# configuration, but search_models are disabled via --only neural.
#SBATCH --job-name=ocb-train-neural
#SBATCH --output=slurm_logs/train_neural_%A_%a.out
#SBATCH --error=slurm_logs/train_neural_%A_%a.err
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-5%4

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

DATASETS=(dayside_north dayside_south nightside_north nightside_south global_north global_south)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
TASK=${TASK:-regression}
CONFIG=${CONFIG:-configs/default.yaml}

echo "[$(date)] [train_neural] ${DATASET} task=${TASK} config=${CONFIG}"
python -m scripts.train --dataset "${DATASET}" --task "${TASK}" --gpu --only neural --config "${CONFIG}"
echo "[$(date)] [train_neural] ${DATASET} complete."
