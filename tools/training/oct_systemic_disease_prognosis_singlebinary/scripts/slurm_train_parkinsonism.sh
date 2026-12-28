#!/bin/bash
#SBATCH --job-name=oct_sb_parkinsonism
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

cd ${EYEAI_ROOT}/tools/training/oct_systemic_disease_prognosis_singlebinary

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

VAL_CACHE=outputs/val_features/val_features.pt
if [ ! -f "$VAL_CACHE" ]; then
    echo "ERROR: val feature cache not found at $VAL_CACHE"
    echo "Run scripts/slurm_extract_val_features.sh first."
    exit 1
fi

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES disease=parkinsonism modality=OCT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python probe/train.py --config configs/config_parkinsonism.yaml

echo "=== job end $(date -Is) ==="
