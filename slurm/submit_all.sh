#!/usr/bin/env bash
# Submit the full OCB prediction pipeline to Dartmouth Discovery.
#
# Usage:
#   cd /path/to/ocb-prediction
#   bash slurm/submit_all.sh
#
# This submits jobs with dependencies so they execute in order:
#   1. Preprocess (single job)
#   2. Train regression (6 parallel array jobs)
#   3. Train classification (6 parallel array jobs, after regression)
#   4. Evaluate + compile (single job, after all training)

set -euo pipefail
mkdir -p slurm_logs

echo "=== Submitting OCB prediction pipeline ==="

# Step 1: Preprocessing
PREPROCESS_JOB=$(sbatch --parsable slurm/preprocess.sbatch)
echo "Submitted preprocess: job ${PREPROCESS_JOB}"

# Step 2: Regression training (6 parallel jobs, depends on preprocessing)
REG_JOB=$(sbatch --parsable --dependency=afterok:${PREPROCESS_JOB} --export=TASK=regression slurm/train_array.sbatch)
echo "Submitted regression training: array job ${REG_JOB}"

# Step 3: Classification training (6 parallel jobs, depends on regression)
# Runs after regression so aggregate regression CSVs exist; could also run in parallel.
CLS_JOB=$(sbatch --parsable --dependency=afterok:${REG_JOB} --export=TASK=classification slurm/train_array.sbatch)
echo "Submitted classification training: array job ${CLS_JOB}"

# Step 4: Evaluation (depends on all training)
EVAL_JOB=$(sbatch --parsable --dependency=afterok:${CLS_JOB} slurm/evaluate.sbatch)
echo "Submitted evaluation: job ${EVAL_JOB}"

echo ""
echo "Pipeline submitted. Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f slurm_logs/train_${REG_JOB}_*.out"
