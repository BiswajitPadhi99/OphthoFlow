#!/bin/bash
#SBATCH --job-name=modality_v2_last_t08
#SBATCH --time=00:40:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G --gpus-per-node=1
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail
cd ${EYEAI_ROOT}/tools/training/modality_detection
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow
V1=outputs/20260610_0434_resnet_modality_detection_resnet_v1
V2=outputs/20260829_0019_resnet_modality_detection_resnet_v2_reject
python probe/eval_reject.py --run_dir "$V2" --ckpt last.pt --tau 0.8
