#!/bin/bash
# Refit PIML_ECPC in colatitude space for all six sectors. Each task
# runs only the (small) PIML MLP; no grid search, no other models.
# Expected wall-clock per task: 10-30 min on a single V100 MIG slice.
#
#SBATCH --job-name=ocb-refit-piml-colat
#SBATCH --output=slurm_logs/refit_piml_%A_%a.out
#SBATCH --error=slurm_logs/refit_piml_%A_%a.err
#SBATCH --partition=gpu_preempt
#SBATCH --array=0-5%6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
# L40s nodes cannot load CUDA for our TF build, so exclude them.
#SBATCH --exclude=l40sx4,l40sx8,adanova01

set -euo pipefail
mkdir -p slurm_logs

source slurm/environment.sh

DATASETS=(dayside_north dayside_south nightside_north nightside_south global_north global_south)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

echo "=== Environment ==="
echo "Node:       $(hostname)"
echo "Python:     $(which python)"
echo "CUDA_VIS:   ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Working dir: $(pwd)"
echo "==================="
echo "[$(date)] [refit_piml] ${DATASET}"

python - <<'PY'
import os, sys
print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','?')}")
try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    print(f"TensorFlow sees {len(gpus)} GPU(s): {gpus}")
    if not gpus:
        print("ERROR: TF cannot see a GPU; exiting 2 so SLURM can retry.")
        sys.exit(2)
except Exception as exc:
    print(f"TensorFlow import failed: {exc}")
    sys.exit(2)
PY

echo "[$(date)] [refit_piml] Launching..."
python -m scripts.refit_piml_colatitude --dataset "${DATASET}" --gpu
echo "[$(date)] [refit_piml] ${DATASET} complete."
