#!/usr/bin/env bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi; export EYEAI_ROOT
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EYEAI_ROOT="${EYEAI_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
: "${EYEAI_DATA:?set EYEAI_DATA (directory for base models and data)}"
MODELS="minimal"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models) MODELS="$2"; shift 2 ;;
    --eyeai-root) EYEAI_ROOT="$2"; shift 2 ;;
    --eyeai-data) EYEAI_DATA="$2"; shift 2 ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if ! command -v hf >/dev/null 2>&1; then
  echo "ERROR: 'hf' CLI not found. pip install -U huggingface_hub" >&2
  exit 1
fi

echo "EYEAI_ROOT=${EYEAI_ROOT}"
echo "EYEAI_DATA=${EYEAI_DATA}"
echo "MODELS=${MODELS}"
echo


hf_get() {
  local repo="$1" file="$2" dir="$3"
  mkdir -p "${dir}"
  echo "==> ${repo}  ${file}"
  if hf download "${repo}" "${file}" --local-dir "${dir}"; then
    echo "    OK -> ${dir}/${file}"
  else
    echo "    FAILED (likely a gate you have not accepted yet)."
    echo "    1. Log in once: hf auth login  (or export HF_TOKEN=...)"
    echo "    2. Visit https://huggingface.co/${repo} and click 'Agree and access repository'."
    echo "    3. Re-run: hf download ${repo} ${file} --local-dir ${dir}"
  fi
  echo
}

hf_get_repo() {
  local repo="$1" dir="$2"
  mkdir -p "${dir}"
  echo "==> ${repo}  (full repo)"
  if hf download "${repo}" --local-dir "${dir}"; then
    echo "    OK -> ${dir}"
  else
    echo "    FAILED (likely a gate you have not accepted yet)."
    echo "    1. Log in once: hf auth login  (or export HF_TOKEN=...)"
    echo "    2. Visit https://huggingface.co/${repo} and click 'Agree and access repository'."
    echo "    3. Re-run: hf download ${repo} --local-dir ${dir}"
  fi
  echo
}

hf_cache() {
  local repo="$1"
  echo "==> ${repo}  (HF cache, HF_HOME=${HF_HOME:-~/.cache/huggingface})"
  hf download "${repo}" || echo "    FAILED, see gate note above."
  echo
}

if [[ "${MODELS}" == "minimal" || "${MODELS}" == "all" ]]; then
  hf_get YukunZhou/RETFound_mae_natureCFP RETFound_mae_natureCFP.pth \
    "${EYEAI_ROOT}/upstream/RETFound/weights/RETFound_mae_natureCFP"
  hf_get YukunZhou/RETFound_mae_natureOCT RETFound_mae_natureOCT.pth \
    "${EYEAI_ROOT}/upstream/RETFound/weights/RETFound_mae_natureOCT"
fi

if [[ "${MODELS}" == "minimal" || "${MODELS}" == "all" ]]; then
  hf_get JerryWzh/RetSAM_public retsam_v1_for_public.ckpt \
    "${EYEAI_ROOT}/upstream/RetSAM/ckpt"
fi

if [[ "${MODELS}" == "minimal" || "${MODELS}" == "all" ]]; then
  hf_get pooyakhosravi/xoct checkpoints_6M/xoct_gn_6M/latest_net_G.pth \
    "${EYEAI_ROOT}/upstream/XOCT/ckpts"
fi

if [[ "${MODELS}" == "minimal" || "${MODELS}" == "all" ]]; then
  hf_get_repo microsoft/llava-med-v1.5-mistral-7b \
    "${EYEAI_DATA}/hf_models/llava-med-v1.5-mistral-7b"
  hf_cache NeuML/pubmedbert-base-embeddings
  hf_cache sentence-transformers/all-MiniLM-L6-v2
fi

if [[ "${MODELS}" == "agents" || "${MODELS}" == "all" ]]; then
  hf_get_repo google/gemma-4-31B-it                    "${EYEAI_DATA}/hf_models/gemma-4-31B-it"
  hf_get_repo google/medgemma-27b-it                   "${EYEAI_DATA}/hf_models/medgemma-27b-it"
  hf_get_repo Qwen/Qwen3.5-122B-A10B-FP8                "${EYEAI_DATA}/hf_models/Qwen3.5-122B-A10B-FP8"
  hf_get_repo zai-org/GLM-4.6V                          "${EYEAI_DATA}/hf_models/GLM-4.6V"
  hf_get_repo OpenGVLab/InternVL3_5-38B                 "${EYEAI_DATA}/hf_models/InternVL3_5-38B"
  hf_get_repo Qwen/Qwen3-14B                            "${EYEAI_DATA}/hf_models/Qwen3-14B"

  echo "==> meta-llama/Llama-4-Scout-17B-16E-Instruct"
  if hf download meta-llama/Llama-4-Scout-17B-16E-Instruct \
      --local-dir "${EYEAI_DATA}/hf_models/Llama-4-Scout-17B-16E-Instruct"; then
    echo "    OK"
  else
    cat <<EOF
    FAILED: this repo requires manual licence acceptance (not auto-approve).
    1. Log in to Hugging Face with an account that has requested access.
    2. Visit https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct
       and accept Meta's community licence (may take time for approval).
    3. Re-run:
       hf download meta-llama/Llama-4-Scout-17B-16E-Instruct \\
         --local-dir ${EYEAI_DATA}/hf_models/Llama-4-Scout-17B-16E-Instruct
EOF
  fi
  echo
fi

echo "Done."
