#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_agent_eval as R
import run_agent_eval_textparsed_toolcalls as _TP


def _unforce() -> None:
    R._DIRECTIVE = {k: "" for k in R._DIRECTIVE}
    _orig = R.render_prompt
    R.render_prompt = lambda it: _orig(it).rstrip("\n")
    probe = {"style": "Bin", "question": "Q?", "options": None}
    if "ANSWER" in R.render_prompt(probe).upper():
        raise SystemExit("ANSWER directive was not removed")
    if R.build_llm is not _TP._build_llm_textparsed:
        raise SystemExit("text-parsed build_llm rebinding did not survive")
    print("[tp unforced] text-parsed tool calls + ANSWER directive removed", flush=True)


if __name__ == "__main__":
    _unforce()
    sys.exit(R.main())
