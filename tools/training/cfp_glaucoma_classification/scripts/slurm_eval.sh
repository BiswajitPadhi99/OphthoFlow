#!/bin/bash
#SBATCH --job-name=cfp_glaucoma_classification_eval
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --output=logs/slurm-eval-%j.out
#SBATCH --error=logs/slurm-eval-%j.err
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail
cd ${EYEAI_ROOT}/tools/training/cfp_glaucoma_classification
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow
echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
RUN_DIR="${RUN_DIR:?set RUN_DIR=outputs/<run>}"
python probe/eval.py --run_dir "${RUN_DIR}"
python ${EYEAI_ROOT}/tools/training/plot_confusion_matrix.py --run_dir "${RUN_DIR}" || true
echo "=== job end $(date -Is) ==="
