#!/bin/bash
#SBATCH --job-name=slo_odoc_eval
#SBATCH --time=04:00:00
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
: "${CONFIG:?set CONFIG=/abs/path/to/config.yaml}"
: "${DATASET:?set DATASET=<dataset_name matching config>}"
: "${OUT_DIR:?set OUT_DIR=/abs/path/to/results/<run>}"

cd ${EYEAI_ROOT}/tools/training/retsam_evaluation
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== eval start $(date -Is) dataset=$DATASET ==="
python inference/run_inference.py --dataset "$DATASET" --config "$CONFIG" --output_dir "$OUT_DIR/predictions/"
python evaluation/compute_metrics.py --dataset "$DATASET" --config "$CONFIG" --predictions_dir "$OUT_DIR/predictions/" --output_dir "$OUT_DIR/"
echo "=== eval end $(date -Is) ==="
