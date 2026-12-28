#!/usr/bin/env python3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

import run_agent_eval as _R
from direct_eval import ITEMS_NONUKB, main


def _unforce() -> None:
    _R._DIRECTIVE = {k: "" for k in _R._DIRECTIVE}
    _orig = _R.render_prompt
    _R.render_prompt = lambda it: _orig(it).rstrip("\n")
    probe = {"style": "Bin", "question": "Q?", "options": None}
    if "ANSWER" in _R.render_prompt(probe).upper():
        raise SystemExit("per-item ANSWER directive was not removed")
    print("[vlm_unforced] ANSWER directive removed from items AND system prompt",
          flush=True)


if __name__ == "__main__":
    _unforce()
    raise SystemExit(main("vlm_unforced", HERE, ITEMS_NONUKB, send_image=True))
