#!/usr/bin/env bash
set -euo pipefail

ORCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${EYEAI_ENVS}/ophthoflow"

PORT=7860
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[$i]}" == "--port" && $((i + 1)) -lt ${#args[@]} ]]; then
    PORT="${args[$((i + 1))]}"
  fi
done

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"

cd "$ORCH_DIR"
echo "OphthoFlow UI starting — open http://localhost:${PORT} in the interactive desktop browser"
exec python -m ui.app "$@"
