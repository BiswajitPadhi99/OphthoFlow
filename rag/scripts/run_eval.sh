#!/usr/bin/env bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; fi; export EYEAI_ROOT
set -uo pipefail

ENV=${EYEAI_ENVS}/ophthoflow
ROOT=${EYEAI_ROOT}/rag
SCRATCH=${EYEAI_DATA}/scratch/knowledge_base
export HF_HOME="$SCRATCH/hf_cache" TRANSFORMERS_CACHE="$SCRATCH/hf_cache/transformers" \
       HUGGINGFACE_HUB_CACHE="$SCRATCH/hf_cache/hub" TMPDIR="$SCRATCH/tmp"
mkdir -p "$TMPDIR"
cd "$ROOT"

"$ENV/bin/python" -m eval.build_gold
"$ENV/bin/python" -m eval.run_eval "$@"
