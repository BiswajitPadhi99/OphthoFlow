#!/usr/bin/env bash
set -euo pipefail
EYEAI_ROOT="${EYEAI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export EYEAI_ROOT
HF_REPO="${EYEAI_HF_REPO:-BiswajitPadhi99/ophthoflow-weights}"
MANIFEST="$EYEAI_ROOT/checkpoints/MANIFEST.sha256"
if [[ "${1:-}" == "--dry-run" ]]; then
  echo "would download $HF_REPO into $EYEAI_ROOT:"
  awk '{print "  " $2}' "$MANIFEST"
  echo "$(wc -l < "$MANIFEST") files"
  exit 0
fi
if command -v hf >/dev/null 2>&1; then
  hf download "$HF_REPO" --local-dir "$EYEAI_ROOT"
else
  huggingface-cli download "$HF_REPO" --local-dir "$EYEAI_ROOT"
fi
rm -f "$EYEAI_ROOT/MANIFEST.sha256"
(cd "$EYEAI_ROOT" && sha256sum --quiet -c "$MANIFEST")
echo "weights verified"
