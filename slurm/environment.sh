#!/usr/bin/env bash
# Shared environment setup for Dartmouth Discovery HPC.
# Source this from all SLURM batch scripts.

module purge
module load python/anaconda3
module load cuda/12.1  # adjust to Discovery's available version

# Activate conda environment
conda activate ocb

# Ensure the package is importable
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH}"

# GPU visibility (set per-job via SLURM --gres)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== Environment ==="
echo "Node:       $(hostname)"
echo "Python:     $(which python)"
echo "CUDA_VIS:   ${CUDA_VISIBLE_DEVICES}"
echo "Working dir: ${SLURM_SUBMIT_DIR}"
echo "==================="
