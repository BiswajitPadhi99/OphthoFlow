#!/bin/bash
#SBATCH --job-name=oct2slo_fid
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

PROJ=${EYEAI_ROOT}/tools/training/oct2slo_generation
cd "$PROJ"

set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ophthoflow
set -u
export TORCH_HOME=${EYEAI_DATA}/scratch/torch_cache

echo "=== fid start $(date -Is) ==="
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} gpu=${CUDA_VISIBLE_DEVICES:-NA}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "### ---- oct2slo_p2p_v1 ----"
python probe/compute_fid.py --config configs/config_oct2slo.yaml
echo "### ---- slo2oct_p2p_v1 ----"
python probe/compute_fid.py --config configs/config_slo2oct.yaml

echo "=== fid end $(date -Is) ==="
