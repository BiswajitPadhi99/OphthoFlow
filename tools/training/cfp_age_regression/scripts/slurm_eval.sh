#!/bin/bash
#SBATCH --job-name=cfp_age_eval
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err


if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail

cd ${EYEAI_ROOT}/tools/training/cfp_age_regression

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

RC=0
python probe/eval.py --run_dir "${RUN_DIR:-outputs/20260515_1447_cls_patch_age_v1}" || RC=$?
echo "eval.py exit code: $RC"
if [ "$RC" -ne 0 ]; then
  echo "NOTE: eval.py exited non-zero. test_results.csv + predictions.csv are"
  echo "      written before the Bland-Altman plot; the plot step needs"
  echo "      matplotlib, which is not installed in ophthoflow."
fi

echo "=== job end $(date -Is) ==="
