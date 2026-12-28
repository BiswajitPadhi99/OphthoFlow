#!/bin/bash
set -euo pipefail

ENV_PREFIX=${EYEAI_ENVS}/ophthoflow-llava

export CONDA_PKGS_DIRS=${EYEAI_ENVS}/.conda_pkgs
export PIP_CACHE_DIR=${EYEAI_ENVS}/.pip_cache
export TMPDIR=${EYEAI_ENVS}/.tmp
mkdir -p "${TMPDIR}"
export MAX_JOBS=4

echo "===== [$(date)] flash-attn install start ====="

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX}"

module load cuda/12.4.1
echo "nvcc: $(which nvcc)"; nvcc --version

pip install "setuptools<70"

pip install flash-attn --no-build-isolation

python -c "import flash_attn; print('flash_attn', flash_attn.__version__)"
echo "===== [$(date)] flash-attn install COMPLETE ====="
