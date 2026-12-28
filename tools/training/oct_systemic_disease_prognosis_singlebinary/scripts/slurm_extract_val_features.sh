#!/bin/bash
#SBATCH --job-name=oct_sb_extract_val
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

cd ${EYEAI_ROOT}/tools/training/oct_systemic_disease_prognosis_singlebinary

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== val feature extraction start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES modality=OCT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python probe/extract_val_features.py --config configs/config_extract_val.yaml

echo "=== val feature extraction end $(date -Is) ==="
