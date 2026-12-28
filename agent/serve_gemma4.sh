#!/bin/bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi; export EYEAI_ROOT
set -uo pipefail
JOBID=${1:?usage: serve_gemma4.sh <jobid> <node> <gpus> <port>}
NODE=${2:?node}; GPUS=${3:?gpus, e.g. 0,1}; PORT=${4:?port}
ROOT=${EYEAI_ROOT}/agent
MODEL=${EYEAI_DATA}/hf_models/gemma-4-31B-it
LOG="$ROOT/runtime/vllm_gemma4_${NODE}_${PORT}.log"
mkdir -p "$ROOT/runtime"

INNER="source /etc/profile.d/lmod.sh; module load vllm/0.23.0; \
export HF_HOME=${EYEAI_DATA}/scratch/hf_cache; \
export CUDA_VISIBLE_DEVICES=${GPUS}; \
trap 'kill -- -\$\$ 2>/dev/null' EXIT INT TERM; \
exec vllm serve ${MODEL} \
  --served-model-name gemma-4-31b \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.88 \
  --max-model-len 65536 \
  --enable-auto-tool-choice --tool-call-parser gemma4 \
  --host 0.0.0.0 --port ${PORT}"

setsid nohup srun --jobid="$JOBID" --overlap -w "$NODE" -n1 \
  bash -lc "$INNER" > "$LOG" 2>&1 < /dev/null &
sleep 2
echo "gemma-4-31b -> ${NODE}:${PORT}  GPUs ${GPUS}  log ${LOG}"
