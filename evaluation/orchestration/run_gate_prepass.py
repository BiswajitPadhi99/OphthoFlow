#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
import argparse, json, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, _os.path.expandvars("${EYEAI_ROOT}/agent"))
from agent.endpoint import Endpoints, BackendOffline
from agent.config import load_config

QUALITY_TOOL = {"CFP": "cfp_quality_assessment", "OCT": "oct_quality_assessment"}


def invoke(base, tool, image_path, timeout):
    r = httpx.post(f"{base}/invoke", json={"tool_name": tool, "args": {},
                                           "image_path": image_path}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def p_good(res):
    labels, probs = res.get("labels"), res.get("probs")
    if labels and probs:
        for i, lab in enumerate(labels):
            if "good" in str(lab).lower():
                return float(probs[i])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only N images")
    ap.add_argument("--margin", type=float, default=1.25,
                    help="score this multiple of the 200 needed per draw unit (gate slack)")
    args = ap.parse_args()

    cfg = load_config()
    try:
        base = Endpoints(cfg["registry_dir"]).tool_base()
    except BackendOffline as e:
        print(f"[offline] {e}")
        sys.exit(2)
    print(f"tool backend: {base}")

    out_path = HERE / "gate_prepass.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            try:
                done.add(json.loads(line)["image_path"])
            except Exception:
                pass
    per_unit = int(200 * args.margin)
    by_unit = defaultdict(list)
    for line in (HERE / "candidates.jsonl").open():
        r = json.loads(line)
        by_unit[(r["scenario_id"], r["branch"])].append(r)
    todo, seen = [], set()
    for rows in by_unit.values():
        rows.sort(key=lambda r: r["rank"])
        for r in rows[:per_unit]:
            p = r["image_path"]
            if p in seen or p in done:
                continue
            seen.add(p)
            todo.append(p)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already done, {len(todo)} to score")

    fh = out_path.open("a")
    n_err = [0]

    def work(path):
        try:
            m = invoke(base, "modality_detection", path, args.timeout)
            if m.get("error"):
                n_err[0] += 1
                return {"image_path": path, "detected_modality": None, "confidence": 0.0,
                        "p_good": None, "error": f"{m['error']}: {str(m.get('detail'))[:160]}"}
            pred = (m.get("pred_label") or "").upper()
            conf = float(m.get("confidence") or 0.0)
            return {"image_path": path, "detected_modality": pred, "confidence": conf,
                    "p_good": None}
        except Exception as e:
            n_err[0] += 1
            return {"image_path": path, "detected_modality": None, "confidence": 0.0,
                    "p_good": None, "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, rec in enumerate(ex.map(work, todo), 1):
            fh.write(json.dumps(rec) + "\n")
            if i % 250 == 0:
                fh.flush()
                print(f"  {i}/{len(todo)}  errors={n_err[0]}", flush=True)
    fh.close()
    print(f"done: {len(todo)} scored, {n_err[0]} errors -> {out_path}")


if __name__ == "__main__":
    main()
