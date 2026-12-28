#!/bin/bash
#SBATCH --job-name=retina_slo_mixed
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=results/slurm_%j.out
#SBATCH --error=results/slurm_%j.err

if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail
cd ${EYEAI_ROOT}/tools/training/cfp_multi_class_classification_retina_database

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ophthoflow

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m probe.train --config configs/config.yaml

RUN_DIR=$(ls -dt results/*/ 2>/dev/null | while read d; do [ -f "${d}best.pt" ] && echo "$d" && break; done)
echo "eval RUN_DIR=$RUN_DIR"
python -m probe.eval --run_dir "$RUN_DIR"

echo "=== job end $(date -Is) ==="
