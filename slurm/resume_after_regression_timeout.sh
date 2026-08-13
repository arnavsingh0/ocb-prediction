#!/usr/bin/env bash
# Resume pipeline when some fast-training array tasks timed out but preprocess
# + other tasks already finished.
#
# Usage (from repo root):
#   bash slurm/resume_after_regression_timeout.sh
#
# 1) Cancels stuck jobs that will never start (DependencyNeverSatisfied / chained deps).
# 2) Re-runs only failed fast-training array indices (default 3,5 = nightside_south, global_south).
# 3) Submits the remainder of the pipeline with Slurm dependencies.
#
# Override failed indices or walltime:
#   REG_ARRAY=3,5 REG_WALLTIME=08:00:00 bash slurm/resume_after_regression_timeout.sh

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm_logs

REG_ARRAY="${REG_ARRAY:-3,5}"
REG_WALLTIME="${REG_WALLTIME:-08:00:00}"
CONFIG="${CONFIG:-configs/fast.yaml}"

echo "=== Cancelling stuck PENDING follow-on jobs ==="
squeue -h -u "${USER}" -t PENDING \
  -n ocb-train-fast,ocb-train-neural,ocb-train-ar,ocb-train-b2i,ocb-plots,ocb-evaluate \
  -o "%i" 2>/dev/null | xargs -r scancel
sleep 2

echo "=== Re-submitting fast regression for array tasks ${REG_ARRAY} (walltime ${REG_WALLTIME}) ==="
REG_JOB=$(sbatch --parsable \
  --array="${REG_ARRAY}" \
  --time="${REG_WALLTIME}" \
  --export=ALL,TASK=regression,CONFIG="${CONFIG}" \
  slurm/train_fast.sbatch)
echo "Submitted fast regression retry: job ${REG_JOB}"

echo "=== Submitting fast classification (full array), after regression retry ==="
CLS_JOB=$(sbatch --parsable \
  --dependency=afterok:"${REG_JOB}" \
  --export=ALL,TASK=classification,CONFIG="${CONFIG}" \
  slurm/train_fast.sbatch)
echo "Submitted fast classification: array job ${CLS_JOB}"

echo "=== Submitting plot + compile after classification ==="
PLOTS_JOB=$(sbatch --parsable --dependency=afterany:"${CLS_JOB}" slurm/plots.sbatch)
echo "Submitted plots/compile: job ${PLOTS_JOB}"

echo "=== Submitting evaluation after classification ==="
EVAL_JOB=$(sbatch --parsable --dependency=afterany:"${CLS_JOB}" slurm/evaluate.sbatch)
echo "Submitted evaluation: job ${EVAL_JOB}"

echo ""
echo "Monitor: squeue -u \$USER"
echo "Logs:    tail -f slurm_logs/train_fast_${REG_JOB}_*.out"
