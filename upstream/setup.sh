#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$HERE" <<'PY'
import json, os, shutil, subprocess, sys
here = sys.argv[1]
lock = json.load(open(os.path.join(here, "upstream.lock")))
for e in lock["repos"]:
    dst = os.path.join(here, e["name"])
    if not os.path.isdir(os.path.join(dst, ".git")):
        subprocess.check_call(["git", "clone", "--quiet", "--filter=blob:none", e["url"], dst])
    subprocess.check_call(["git", "-C", dst, "checkout", "--quiet", "--force", e["commit"]])
    if e.get("patch"):
        p = os.path.join(here, e["patch"])
        if subprocess.call(["git", "-C", dst, "apply", "--check", "--reverse", "--quiet", p]) != 0:
            subprocess.check_call(["git", "-C", dst, "apply", p])
    for rel in e.get("added", []):
        s = os.path.join(here, "added", e["name"], rel); d = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copyfile(s, d)
    print(f"ok  {e['name']:32s} {e['commit'][:7]}  patch={'yes' if e.get('patch') else 'no'}  added={len(e.get('added', []))}")
PY
