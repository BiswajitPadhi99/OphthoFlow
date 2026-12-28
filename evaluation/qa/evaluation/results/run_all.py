#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import metric_lib as M

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tools", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    print("=== baselines ===", flush=True)
    subprocess.run([sys.executable, "baselines.py"], cwd=HERE, check=True)
    print("\n=== arms ===", flush=True)
    fails = []
    for arm in M.roster():
        cmd = [sys.executable, "score_arm.py", arm["name"]]
        if a.no_tools:
            cmd.append("--no-tools")
        t = time.time()
        p = subprocess.run(cmd, cwd=HERE)
        if p.returncode:
            fails.append(arm["name"])
            print(f"  !! FAILED {arm['name']}", flush=True)
        else:
            print(f"     ({time.time()-t:.0f}s)", flush=True)
    print("\n=== summary ===", flush=True)
    subprocess.run([sys.executable, "summarize.py"], cwd=HERE, check=True)
    print(f"\ndone in {time.time()-t0:.0f}s" + (f"  FAILURES: {fails}" if fails else "  all ok"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
