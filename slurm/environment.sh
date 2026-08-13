#!/usr/bin/env bash
# Shared environment setup for SLURM jobs.
# On Dartmouth Discovery this sources the site conda. Anywhere else, activate
# your own env (venv or conda) before submitting, or set OCB_CONDA_ENV.

DISCOVERY_CONDA="/optnfs/common/miniconda3/etc/profile.d/conda.sh"

if [[ -f "${DISCOVERY_CONDA}" ]]; then
  if command -v module >/dev/null 2>&1; then
    module purge
    # Pip GPU wheels bundle their own CUDA. Loading cuda/* here can break them.
    #   export OCB_LOAD_CUDA_MODULE=1
    if [[ "${OCB_LOAD_CUDA_MODULE:-0}" == "1" ]]; then
      module load cuda/12.3
    fi
  fi
  # shellcheck source=/dev/null
  source "${DISCOVERY_CONDA}"
  conda activate "${OCB_CONDA_ENV:-ocb}"
elif command -v conda >/dev/null 2>&1; then
  # conda.sh is already initialized in some login shells
  conda activate "${OCB_CONDA_ENV:-ocb}" 2>/dev/null || true
fi

export PYTHONPATH="${SLURM_SUBMIT_DIR:-.}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"

echo "=== Environment ==="
echo "Node:        $(hostname)"
echo "Python:      $(command -v python)"
echo "CUDA_VIS:    ${CUDA_VISIBLE_DEVICES}"
echo "Working dir: ${SLURM_SUBMIT_DIR:-.}"
echo "==================="
