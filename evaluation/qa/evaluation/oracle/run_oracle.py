#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import argparse
import collections
import glob
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resolve import resolve

HERE = Path(__file__).resolve().parent
LLM_EVAL = HERE.parents[1]
REGISTRY = Path(_os.path.expandvars("${EYEAI_ROOT}/agent/registry/tool_backend_endpoint.json"))


def tool_base(override: str | None = None) -> str:
    if override:
        return override if override.startswith("http") else f"http://{override}"
    d = json.loads(REGISTRY.read_text())
    return f"http://{d['host']}:{d['port']}"


def load_items(args):
    rows = [json.loads(l) for l in (LLM_EVAL / "v1_selected" / "items.jsonl").open()]
    if args.ids_file:
        keep = {l.strip() for l in Path(args.ids_file).read_text().splitlines() if l.strip()}
        rows = [r for r in rows if r["item_id"] in keep]
        missing = keep - {r["item_id"] for r in rows}
        if missing:
            sys.exit(f"--ids-file: {len(missing):,} unknown item_ids, e.g. {sorted(missing)[:3]}")
    if args.content_type:
        keep = set(args.content_type.split(","))
        rows = [r for r in rows if r["content_type"] in keep]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def cell_index(smap):
    by = {}
    for k, v in smap.items():
        ds, ct, st = k.split("::")
        by[(ct, st, ds)] = v
    return by


def strat_for(r, by):
    pre = f"{r['content_type']}_{r['style']}_"
    if not r["item_id"].startswith(pre):
        return None
    return by.get((r["content_type"], r["style"], r["item_id"][len(pre):].rsplit("_", 1)[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--content-type")
    ap.add_argument("--ids-file", help="file of item_ids (one per line) to restrict the run to")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--backend", help="tool-backend base URL (host:port). Overrides the registry, "
                                      "so shards can target one backend each.")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"

    smap = json.loads((HERE / "oracle_map.json").read_text())
    by = cell_index(smap)
    items = load_items(args)

    done = set()
    if res_path.exists():
        for line in res_path.open():
            try:
                done.add(json.loads(line)["item_id"])
            except Exception:
                pass
    todo = [r for r in items if r["item_id"] not in done]

    SUBPROC = {"seg", "gen"}
    fam = {}
    for f in glob.glob(str(Path(_os.path.expandvars("${EYEAI_ROOT}/tools/inference/manifests/*.yaml")))):
        d = yaml.safe_load(open(f))
        if d and d.get("tool_name"):
            fam[d["tool_name"]] = d.get("family", "probe")
    keyed = []
    for r in todo:
        s = strat_for(r, by)
        if s is None:
            continue
        keyed.append((s["tool"], r, s))
    keyed.sort(key=lambda x: (fam.get(x[0], "probe") in SUBPROC, x[0]))

    n_sub = sum(1 for k in keyed if fam.get(k[0], "probe") in SUBPROC)
    print(f"items {len(items):,}  done {len(done):,}  todo {len(keyed):,}")
    print(f"tools involved: {len(set(k[0] for k in keyed))}  "
          f"(fast {len(keyed)-n_sub:,} first, then {n_sub:,} subprocess/seg)")
    base = tool_base(args.backend)
    print(f"backend {base}")

    lock = threading.Lock()
    fh = res_path.open("a")
    stat = collections.Counter()
    t0 = time.time()

    def work(job):
        tool, r, s = job
        rec = {"item_id": r["item_id"], "content_type": r["content_type"],
               "style": r["style"], "tool": tool, "gold": r.get("answer")}
        try:
            resp = httpx.post(f"{base}/invoke", timeout=600.0, json={
                "tool_name": tool, "image_path": r["image_path"], "args": {}})
            resp.raise_for_status()
            o = resp.json()
        except Exception as e:
            rec.update(status="backend_error", detail=type(e).__name__)
            return rec
        rr = resolve(r, o, s)
        rec.update(status=rr.status, pred=sorted(rr.value) if isinstance(rr.value, set)
                   else rr.value, detail=rr.detail, raw=o)
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, rec in enumerate(ex.map(work, keyed), 1):
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            stat[rec["status"]] += 1
            if i % 200 == 0:
                rate = i / (time.time() - t0) * 60
                eta = (len(keyed) - i) / max(rate, 1e-9)
                print(f"  {i:,}/{len(keyed):,}  {rate:5.1f} items/min  ETA {eta:5.1f} min  "
                      f"{dict(stat)}")
    fh.close()
    print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {res_path}")
    for k, v in stat.most_common():
        print(f"  {k:24}{v:>7,}")


if __name__ == "__main__":
    main()
