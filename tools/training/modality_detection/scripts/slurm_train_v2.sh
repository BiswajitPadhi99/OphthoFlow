#!/bin/bash
#SBATCH --job-name=modality_v2_reject
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus-per-node=1
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail
cd ${EYEAI_ROOT}/tools/training/modality_detection

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

export RUN_STAMP=$(date +%Y%m%d_%H%M)
CFG=configs/config_resnet_v2.yaml

python probe/train.py --config "$CFG"

RUN_NAME=$(cat outputs/${RUN_STAMP}_resnet_modality_detection_resnet_v2_reject/RUN_NAME)
python probe/eval.py --run_dir outputs/${RUN_NAME}
