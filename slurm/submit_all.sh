#!/usr/bin/env bash
# Submit the full OCB prediction pipeline on Dartmouth Discovery.
#
# Dependency graph:
#
#   preprocess
#     |-> train_fast(regression)  -> train_fast(classification) -+
#     |                              |                           |
#     |                              +-> train_neural(regression)-+
#     |                              +-> train_ar                 -+
#     |                              +-> train_b2i                -+
#     |                              +-> train_quantile           -+
#     |                                                            |
#     +-----------------------> plots+compile (afterany) <---------+
#     +-----------------------> evaluate   (afterany) <-----------+
#
# The compile/plots step uses ``afterany`` so a single failed sector doesn't
# strand the whole pipeline — sharded outputs are merged from whatever
# completed.

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm_logs

CONFIG_FAST="${CONFIG_FAST:-configs/fast.yaml}"
CONFIG_DEFAULT="${CONFIG_DEFAULT:-configs/default.yaml}"

echo "=== Submitting OCB prediction pipeline ==="

PREPROCESS_JOB=$(sbatch --parsable slurm/preprocess.sbatch)
echo "Submitted preprocess: job ${PREPROCESS_JOB}"

FAST_REG_JOB=$(sbatch --parsable \
  --dependency=afterok:"${PREPROCESS_JOB}" \
  --export=ALL,TASK=regression,CONFIG="${CONFIG_FAST}" \
  slurm/train_fast.sbatch)
echo "Submitted fast regression array: ${FAST_REG_JOB}"

FAST_CLS_JOB=$(sbatch --parsable \
  --dependency=afterok:"${FAST_REG_JOB}" \
  --export=ALL,TASK=classification,CONFIG="${CONFIG_FAST}" \
  slurm/train_fast.sbatch)
echo "Submitted fast classification array: ${FAST_CLS_JOB}"

NEURAL_JOB=$(sbatch --parsable \
  --dependency=afterok:"${FAST_REG_JOB}" \
  --export=ALL,TASK=regression,CONFIG="${CONFIG_DEFAULT}" \
  slurm/train_neural.sbatch)
echo "Submitted neural regression array: ${NEURAL_JOB}"

AR_JOB=$(sbatch --parsable \
  --dependency=afterok:"${FAST_REG_JOB}" \
  --export=ALL,CONFIG="${CONFIG_FAST}" \
  slurm/train_ar.sbatch)
echo "Submitted AR-OCB array: ${AR_JOB}"

B2I_JOB=$(sbatch --parsable \
  --dependency=afterok:"${FAST_REG_JOB}" \
  --export=ALL,CONFIG="${CONFIG_FAST}" \
  slurm/train_b2i.sbatch)
echo "Submitted b2i-prior array: ${B2I_JOB}"

QUANT_JOB=$(sbatch --parsable \
  --dependency=afterok:"${FAST_REG_JOB}" \
  --export=ALL,CONFIG="${CONFIG_FAST}" \
  slurm/train_quantile.sbatch)
echo "Submitted quantile-regression array: ${QUANT_JOB}"

# compile + plots runs afterany so one failed sector doesn't kill the figure
# stage. It merges shards from whatever completed successfully.
PLOTS_JOB=$(sbatch --parsable \
  --dependency="afterany:${FAST_CLS_JOB}:${NEURAL_JOB}:${AR_JOB}:${B2I_JOB}:${QUANT_JOB}" \
  --export=ALL,CONFIG="${CONFIG_DEFAULT}" \
  slurm/plots.sbatch)
echo "Submitted compile+plots: ${PLOTS_JOB}"

# Evaluation reads the merged hyperparameters written by compile_results, so
# it waits on the plots job.
EVAL_JOB=$(sbatch --parsable \
  --dependency=afterany:"${PLOTS_JOB}" \
  slurm/evaluate.sbatch)
echo "Submitted evaluation: ${EVAL_JOB}"

echo ""
echo "Pipeline submitted. Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f slurm_logs/train_fast_${FAST_REG_JOB}_*.out"
