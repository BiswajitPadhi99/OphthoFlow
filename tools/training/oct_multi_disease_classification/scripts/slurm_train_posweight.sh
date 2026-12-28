#!/bin/bash
#SBATCH --job-name=octmd_pw
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=outputs/oct_multidisease_posweight_v1/slurm_%j.out
#SBATCH --error=outputs/oct_multidisease_posweight_v1/slurm_%j.err


if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail
cd ${EYEAI_ROOT}/tools/training/oct_multi_disease_classification/

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES variant=v1_posweight"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m probe.train \
    --config configs/config_posweight.yaml \
    --imbalance posweight \
    --run-name oct_multidisease_posweight_v1

echo "=== job end $(date -Is) ==="
