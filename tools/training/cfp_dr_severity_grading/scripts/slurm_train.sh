#!/bin/bash
#SBATCH --job-name=cfp_severity
#SBATCH --time=08:00:00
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

if [[ $# -ne 1 ]]; then
  echo "usage: sbatch $0 <config_path>" >&2
  exit 2
fi
CONFIG="$1"

cd ${EYEAI_ROOT}/tools/training/cfp_dr_severity_grading

if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: config not found: $CONFIG" >&2
  exit 3
fi

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES config=$CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python probe/train.py --config "$CONFIG"

echo "=== job end $(date -Is) ==="
