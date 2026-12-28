#!/bin/bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; fi; export EYEAI_ROOT
set -uo pipefail
ROOT=${EYEAI_ROOT}/agent
cd "$ROOT"; mkdir -p runtime registry
source "$(conda info --base)/etc/profile.d/conda.sh"
H=$(hostname -f)
export HF_HOME=${EYEAI_DATA}/hf_cache
NODE=${H%%.*}

conda activate ophthoflow
EYEAI_HOST="$H" EYEAI_PORT=8901 EYEAI_DEVICE=cuda \
  setsid nohup uvicorn backend.tool_server:app --host 0.0.0.0 --port 8901 \
  > "runtime/tool_backend.${NODE}.log" 2>&1 < /dev/null &
echo "tool-backend launching on ${H}:8901 (ophthoflow, cuda)"

conda activate ${EYEAI_ENVS}/ophthoflow
EYEAI_HOST="$H" EYEAI_PORT=8902 \
  setsid nohup uvicorn backend.rag_server:app --host 0.0.0.0 --port 8902 \
  > "runtime/rag_backend.${NODE}.log" 2>&1 < /dev/null &
echo "rag-backend launching on ${H}:8902 (ophthoflow)"

sleep 3
echo "--- processes ---"; pgrep -af "uvicorn backend" | grep -v pgrep || true
echo "launched on ${H}. RAG warms the embedder ~60-90s. Check readiness with:"
echo "   cat ${ROOT}/registry/tool_backend_endpoint.json ; cat ${ROOT}/registry/rag_backend_endpoint.json"
