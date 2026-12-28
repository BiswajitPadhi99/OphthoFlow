#!/bin/bash
#SBATCH --job-name=retsam_eval_e_ophtha_ex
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

cd ${EYEAI_ROOT}/tools/training/retsam_evaluation

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=${CUDA_VISIBLE_DEVICES:-NA} dataset=e_ophtha_ex"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python inference/run_inference.py \
    --dataset e_ophtha_ex \
    --config configs/e_ophtha_ex.yaml \
    --output_dir results/e_ophtha_ex/predictions/

python evaluation/compute_metrics.py \
    --dataset e_ophtha_ex \
    --predictions_dir results/e_ophtha_ex/predictions/ \
    --output_dir results/e_ophtha_ex/


echo "=== job end $(date -Is) ==="
