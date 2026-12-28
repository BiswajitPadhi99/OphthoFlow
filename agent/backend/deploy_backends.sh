#!/bin/bash
#SBATCH --job-name=ophthoflow_backends
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION_4GPU}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gpus-per-node=4
#SBATCH --time=20:00:00
#SBATCH --output=${EYEAI_ROOT}/agent/runtime/backends-%j.out
#SBATCH --error=${EYEAI_ROOT}/agent/runtime/backends-%j.err
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; fi; export EYEAI_ROOT
set -uo pipefail

ROOT=${EYEAI_ROOT}/agent
cd "$ROOT"
mkdir -p runtime
source "$(conda info --base)/etc/profile.d/conda.sh"
HOST=$(hostname -f)
export HF_HOME=${EYEAI_DATA}/hf_cache
TOOL_PORT=8901
RAG_PORT=8902

echo "=== OphthoFlow backends deploy on ${HOST} (job ${SLURM_JOB_ID}) $(date -Is) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true

conda activate ophthoflow
EYEAI_HOST="$HOST" EYEAI_PORT="$TOOL_PORT" EYEAI_DEVICE=cuda \
  nohup uvicorn backend.tool_server:app --host 0.0.0.0 --port "$TOOL_PORT" \
  > "runtime/tool_backend.${SLURM_JOB_ID}.log" 2>&1 &
TOOL_PID=$!
echo "tool-backend (ophthoflow, cuda) pid=${TOOL_PID} -> ${HOST}:${TOOL_PORT}"

conda activate ${EYEAI_ENVS}/ophthoflow
EYEAI_HOST="$HOST" EYEAI_PORT="$RAG_PORT" \
  nohup uvicorn backend.rag_server:app --host 0.0.0.0 --port "$RAG_PORT" \
  > "runtime/rag_backend.${SLURM_JOB_ID}.log" 2>&1 &
RAG_PID=$!
echo "rag-backend (ophthoflow) pid=${RAG_PID} -> ${HOST}:${RAG_PORT}"

trap 'echo "stopping backends"; kill "$TOOL_PID" "$RAG_PID" 2>/dev/null' EXIT TERM INT

for i in $(seq 1 40); do
  sleep 5
  th=$(curl -s "localhost:${TOOL_PORT}/health" 2>/dev/null || true)
  rh=$(curl -s "localhost:${RAG_PORT}/health"  2>/dev/null || true)
  if echo "$th" | grep -q '"ok"' && echo "$rh" | grep -q '"ok"'; then
    echo "BOTH BACKENDS READY  tool=${th}  rag=${rh}"
    break
  fi
done
echo "--- registries ---"; cat registry/tool_backend_endpoint.json 2>/dev/null; echo
cat registry/rag_backend_endpoint.json 2>/dev/null; echo
echo "Serving on ${HOST} until walltime. Start the agent from a login node: python cli.py --model <name>"

wait
