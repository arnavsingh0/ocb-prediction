#!/bin/bash
# Comprehensive GPU training wave: fast ML search + physics-informed
# variants (MonotoneXGB, Residual-*, BayesRidgeSigned, PIML_ECPC) in
# a single sweep. PIML_ECPC requires TF-GPU visibility; XGBoost runs
# on CUDA via device=cuda when a GPU is allocated.
#
# Dartmouth Discovery: gpuq has 5-day walltime cap, %4 concurrent; v100_12
# is the V100 partition for higher-throughput Keras work.
#SBATCH --job-name=ocb-train-gpu
#SBATCH --output=slurm_logs/train_gpu_%A_%a.out
#SBATCH --error=slurm_logs/train_gpu_%A_%a.err
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-5%4

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

DATASETS=(dayside_north dayside_south nightside_north nightside_south global_north global_south)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
TASK=${TASK:-both}
CONFIG=${CONFIG:-configs/default.yaml}

echo "[$(date)] [train_gpu] ${DATASET} task=${TASK} config=${CONFIG}"
echo "[$(date)] [train_gpu] Reporting CUDA visibility for TF/XGBoost..."
python - <<'PY'
import os
print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','?')}")
try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    print(f"TensorFlow sees {len(gpus)} GPU(s): {gpus}")
except Exception as exc:  # noqa: BLE001
    print(f"TensorFlow import failed: {exc}")
try:
    import xgboost as xgb
    print(f"xgboost version: {xgb.__version__}")
except Exception as exc:  # noqa: BLE001
    print(f"xgboost import failed: {exc}")
PY

echo "[$(date)] [train_gpu] Launching trainer..."
python -m scripts.train --dataset "${DATASET}" --task "${TASK}" --gpu --config "${CONFIG}"
echo "[$(date)] [train_gpu] ${DATASET} complete."
