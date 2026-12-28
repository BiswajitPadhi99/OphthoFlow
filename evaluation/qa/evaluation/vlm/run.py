#!/usr/bin/env python3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from direct_eval import ITEMS_NONUKB, main

if __name__ == "__main__":
    raise SystemExit(main("vlm", HERE, ITEMS_NONUKB, send_image=True))
