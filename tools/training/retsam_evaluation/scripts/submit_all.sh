#!/bin/bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail

cd ${EYEAI_ROOT}/tools/training/retsam_evaluation

DATASETS=(chaksu drive e_ophtha_ex fives g1020 hei_med hrf origa)
declare -A JOB_IDS

for dataset in "${DATASETS[@]}"; do
  JOB_ID=$(sbatch --parsable scripts/slurm_inference_${dataset}.sh)
  JOB_IDS[$dataset]=$JOB_ID
  echo "submitted ${dataset}: job_id=${JOB_ID}"
done

{
  echo ""
  echo "## Submission $(date -Is)"
  for dataset in "${DATASETS[@]}"; do
    echo "- ${dataset}: job_id=${JOB_IDS[$dataset]}"
  done
} >> docs/inference_monitoring.md
