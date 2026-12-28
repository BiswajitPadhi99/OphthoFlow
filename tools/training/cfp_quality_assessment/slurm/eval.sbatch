#!/bin/bash
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --job-name=cfp_eval
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=${EYEAI_ROOT}/tools/training/cfp_quality_assessment/logs/slurm_eval_%j.log


if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail

PROJ=${EYEAI_ROOT}/tools/training/cfp_quality_assessment
cd "$PROJ"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ophthoflow

echo "host=$(hostname)  job=${SLURM_JOB_ID}  start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for RUN in 20260514_1543_cls_iqa_v1 20260514_1546_cls_patch_iqa_v1; do
    echo "=================== eval ${RUN} ==================="
    python probe/eval.py --run_dir "outputs/${RUN}"
done

echo "done=$(date)"
