#!/bin/bash
# Targeted rerun of a single sector on a GPU node. Used when an array
# task of slurm/train_gpu.sbatch landed on a node where TensorFlow
# could not load CUDA and therefore skipped PIML_ECPC.
#
# Usage:
#   DATASET=dayside_south sbatch slurm/train_gpu_rerun.sbatch
#
# Slurm defaults to dayside_south if DATASET is unset.
#SBATCH --job-name=ocb-train-gpu-rerun
#SBATCH --output=slurm_logs/train_gpu_rerun_%j.out
#SBATCH --error=slurm_logs/train_gpu_rerun_%j.err
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

DATASET=${DATASET:-dayside_south}
TASK=${TASK:-regression}
CONFIG=${CONFIG:-configs/default.yaml}

echo "[$(date)] [train_gpu_rerun] ${DATASET} task=${TASK} config=${CONFIG}"
python - <<'PY'
import os, sys
print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','?')}")
try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    print(f"TensorFlow sees {len(gpus)} GPU(s): {gpus}")
    # Fail fast if TF cannot see a GPU: the whole point of this script
    # is to pick up the PIML_ECPC row that a CUDA-less node dropped.
    if not gpus:
        print("ERROR: TensorFlow cannot see a GPU; exiting 2 so the scheduler retries.")
        sys.exit(2)
except Exception as exc:  # noqa: BLE001
    print(f"TensorFlow import failed: {exc}")
    sys.exit(2)
PY

echo "[$(date)] [train_gpu_rerun] Launching trainer..."
python -m scripts.train --dataset "${DATASET}" --task "${TASK}" --gpu --config "${CONFIG}"
echo "[$(date)] [train_gpu_rerun] ${DATASET} complete."
