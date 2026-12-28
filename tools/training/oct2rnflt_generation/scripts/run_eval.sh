#!/bin/bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail
CONFIG=${1:?usage: run_eval.sh <config.yaml>}

cd ${EYEAI_ROOT}/tools/training/oct2rnflt_generation
set +u
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ophthoflow
set -u

RUN_TAG=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_tag'])" "$CONFIG")

python probe/pick_best_checkpoint.py --config "$CONFIG"
BEST=$(cat "outputs/${RUN_TAG}/best_epoch.txt")
echo "best epoch = $BEST"

python probe/eval.py --config "$CONFIG" --epoch "$BEST"
python probe/generate_visual_samples.py --config "$CONFIG"
