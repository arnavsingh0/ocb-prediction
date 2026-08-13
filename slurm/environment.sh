#!/usr/bin/env bash
# Shared environment setup for Dartmouth Discovery HPC.
# Source this from all SLURM batch scripts.

module purge

# Pip PyTorch/TensorFlow wheels bundle their own CUDA userland. Loading the cluster
# `cuda/*` module first can prepend mismatched libcudart to LD_LIBRARY_PATH and trigger
# PyTorch "Error 302: Error loading CUDA libraries" on GPU nodes while Slurm still
# allocated a GPU. Enable only if you intentionally use a stack built against this module:
#   export OCB_LOAD_CUDA_MODULE=1
if [[ "${OCB_LOAD_CUDA_MODULE:-0}" == "1" ]]; then
  module load cuda/12.3
fi

# Do not `module load python/anaconda3` here: it prepends anaconda3 to PATH and prevents
# `conda activate ocb` from switching the job's Python interpreter.

# conda is shell functions; required in non-interactive batch jobs (see RCD conda-python docs)
source /optnfs/common/miniconda3/etc/profile.d/conda.sh

# Activate conda environment (create with: conda create -n ocb python=3.11 -y && pip install -e ".[dev]")
conda activate ocb

# Ensure the package is importable (PYTHONPATH may be unset under `set -u`)
export PYTHONPATH="${SLURM_SUBMIT_DIR:-.}${PYTHONPATH:+:${PYTHONPATH}}"

# GPU visibility (set per-job via SLURM --gres)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# sklearn/xgboost use n_jobs=-1; cap BLAS threads to avoid CPU oversubscription on the node
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"

echo "=== Environment ==="
echo "Node:       $(hostname)"
echo "Python:     $(which python)"
echo "CUDA_VIS:   ${CUDA_VISIBLE_DEVICES}"
echo "Working dir: ${SLURM_SUBMIT_DIR}"
echo "==================="
