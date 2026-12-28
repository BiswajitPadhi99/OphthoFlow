#!/usr/bin/env python3
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
import sys
from pathlib import Path

sys.path.insert(0, _os.path.expandvars("${EYEAI_ROOT}/evaluation/qa/evaluation"))

import run_agent_eval_textparsed_toolcalls
import run_orchestration_eval as R

if __name__ == "__main__":
    R.main()
