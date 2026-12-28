#!/usr/bin/env python3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from direct_eval import ITEMS_FULL, main

if __name__ == "__main__":
    raise SystemExit(main("blind", HERE, ITEMS_FULL, send_image=False))
