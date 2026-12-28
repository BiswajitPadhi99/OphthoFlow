#!/bin/bash
#SBATCH --job-name=slo_odoc_train
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --output=${EYEAI_ROOT}/tools/training/slo_od_oc_segmentation/logs/slurm-%j.out
#SBATCH --error=${EYEAI_ROOT}/tools/training/slo_od_oc_segmentation/logs/slurm-%j.err

if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail
: "${MODE:?set MODE=frozen|full}"
: "${LR:?set LR}"
: "${OUT_DIR:?set OUT_DIR}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-4}"

cd ${EYEAI_ROOT}/tools/training/slo_od_oc_segmentation
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== train start $(date -Is) mode=$MODE lr=$LR batch=$BATCH_SIZE ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python train.py --mode "$MODE" --lr "$LR" --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --out_dir "$OUT_DIR"
echo "=== train end $(date -Is) ==="
