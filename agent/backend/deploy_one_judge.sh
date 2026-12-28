#!/bin/bash
#SBATCH --job-name=ophthoflow_judge
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION_4GPU}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=400G
#SBATCH --gpus-per-node=4
#SBATCH --time=10:00:00
#SBATCH --output=${EYEAI_ROOT}/agent/runtime/judge1-%j.out
#SBATCH --error=${EYEAI_ROOT}/agent/runtime/judge1-%j.err
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; fi; export EYEAI_ROOT
set -uo pipefail
NAME=${1:?model name}
ROOT=${EYEAI_ROOT}/agent
HF=${EYEAI_DATA}/scratch/hf_cache
M=${EYEAI_DATA}/hf_models
cd "$ROOT" || exit 1
mkdir -p runtime registry/judges
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK

case "$NAME" in
  glm-4.6v)      PATH_=$M/GLM-4.6V;                          TP=4; UTIL=0.88; LEN=24576 ;;
  llama-4-scout) PATH_=$M/Llama-4-Scout-17B-16E-Instruct;    TP=4; UTIL=0.88; LEN=24576 ;;
  qwen3.5-122b)  PATH_=$M/Qwen3.5-122B-A10B-FP8;             TP=4; UTIL=0.85; LEN=65536 ;;
  *) echo "unknown judge $NAME"; exit 2 ;;
esac
NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
echo "=== $NAME on $NODE (job $SLURM_JOB_ID) $(date -Is) ==="

srun --jobid="$SLURM_JOB_ID" --overlap -w "$NODE" -n1 bash -lc \
  "source /etc/profile.d/lmod.sh; module load vllm/0.23.0; export HF_HOME=$HF; \
   setsid vllm serve $PATH_ --served-model-name $NAME --tensor-parallel-size $TP \
     --gpu-memory-utilization $UTIL --max-model-len $LEN --host 0.0.0.0 --port 8000 & pid=\$!; \
   trap \"kill -TERM -- -\$pid 2>/dev/null\" EXIT INT TERM; wait \$pid" \
  > "runtime/judge_${NAME}.log" 2>&1 &
PID=$!
trap 'echo stopping; kill $PID 2>/dev/null' EXIT TERM INT

URL="http://${NODE}${NODE_DOMAIN:+.$NODE_DOMAIN}:8000"
for t in $(seq 1 180); do
  sleep 30
  if curl -sf "$URL/v1/models" >/dev/null 2>&1; then
    printf '{"name": "%s", "url": "%s/v1/chat/completions", "node": "%s", "job": "%s"}\n' \
      "$NAME" "$URL" "$NODE" "$SLURM_JOB_ID" > "registry/judges/${NAME}.json"
    echo "READY after $((t*30))s -> $URL"; break
  fi
done
wait
