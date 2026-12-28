#!/bin/bash
#SBATCH --job-name=cfp_sb_eval
#SBATCH --time=03:00:00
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

cd ${EYEAI_ROOT}/tools/training/cfp_systemic_disease_prognosis_singlebinary

source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow

echo "=== eval start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES modality=CFP"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for r in outputs/*singlebinary*/; do
    [ -f "${r}config.yaml" ] || { echo "skip $r (no config.yaml)"; continue; }
    echo "----- eval $r -----"
    python probe/eval.py --run_dir "$r"
done

echo "=== summarize all 6 diseases ==="
python probe/summarize_all.py --output_root outputs

echo "=== eval end $(date -Is) ==="
