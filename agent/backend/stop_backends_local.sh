#!/bin/bash
if [ -z "${EYEAI_ROOT:-}" ]; then case "${BASH_SOURCE[0]:-}" in ""|*/slurm_script) echo "set EYEAI_ROOT before sbatch/stdin invocation" >&2; exit 2;; esac; EYEAI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; fi; export EYEAI_ROOT
pkill -f "uvicorn backend.tool_server:app" && echo "stopped tool-backend" || echo "tool-backend not running"
pkill -f "uvicorn backend.rag_server:app"  && echo "stopped rag-backend"  || echo "rag-backend not running"
