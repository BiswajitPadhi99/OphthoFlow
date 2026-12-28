#!/bin/bash
#SBATCH --job-name=jsiec_39cls
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --partition=${SLURM_PARTITION_2GPU}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err


if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail

cd ${EYEAI_ROOT}/tools/training/cfp_multi_class_classification_jsiec

PYBIN=${EYEAI_ENVS}/ophthoflow/bin/python

echo "=== job start $(date -Is) ==="
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES"
echo "task: JSIEC 39-class CFP multi-class classification"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$PYBIN -m probe.train --config configs/config.yaml

RUN_DIR=$(ls -dt outputs/*/ | head -n 1)
echo "=== eval on best-val checkpoint: $RUN_DIR ==="
$PYBIN -m probe.eval --run_dir "$RUN_DIR"

echo "=== job end $(date -Is) ==="
