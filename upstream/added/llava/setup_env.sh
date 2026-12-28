#!/bin/bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail

ENV_PREFIX=${EYEAI_ENVS}/ophthoflow-llava
REPO=${EYEAI_ROOT}/upstream/llava

export CONDA_PKGS_DIRS=${EYEAI_ENVS}/.conda_pkgs
export PIP_CACHE_DIR=${EYEAI_ENVS}/.pip_cache
export TMPDIR=${EYEAI_ENVS}/.tmp
mkdir -p "${TMPDIR}"

echo "===== [$(date)] Starting LLaVA env setup at ${ENV_PREFIX} ====="
echo "CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS}"
echo "PIP_CACHE_DIR=${PIP_CACHE_DIR}"
echo "TMPDIR=${TMPDIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda create -p "${ENV_PREFIX}" python=3.10 -y

conda activate "${ENV_PREFIX}"
echo "Active python: $(which python)"
python --version

pip install --upgrade pip
cd "${REPO}"
pip install -e .

pip install -e ".[train]"

module load cuda/12.4.1
echo "nvcc: $(which nvcc)"
nvcc --version
pip install flash-attn --no-build-isolation

echo "===== [$(date)] LLaVA env setup COMPLETE ====="
