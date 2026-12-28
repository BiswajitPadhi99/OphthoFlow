from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import argparse
import atexit
import json
import os
import random
import re
import shutil
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ORCH = Path(_os.path.expandvars("${EYEAI_ROOT}/agent"))
sys.path.insert(0, str(ORCH))
from agent.audit import scrub_text
from agent.config import load_config
from agent.endpoint import BackendOffline, Endpoints
from agent.graph import Ctx, build_graph
from agent.llm import build_llm
from langchain_core.callbacks import BaseCallbackHandler

HERE = Path(__file__).resolve().parent
POOL = HERE.parent
DEFAULT_ITEMS = POOL / "v1_selected" / "items.jsonl"
RUNS_ROOT = HERE / "runs"


_DIRECTIVE = {"Bin": "", "MCQ": "", "Ord": "", "Multi": "", "Short": ""}
_ANS = re.compile(r"ANSWER:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def acquire_lock(run_dir: Path, force: bool = False) -> None:
    lock = run_dir / "RUNNING.lock"
    if lock.exists() and not force:
        try:
            d = json.loads(lock.read_text())
        except Exception:
            d = {}
        same_host = d.get("host") == socket.gethostname()
        alive = False
        if same_host and d.get("pid"):
            try:
                os.kill(int(d["pid"]), 0)
                alive = True
            except (OSError, ValueError):
                alive = False
        if alive:
            sys.exit(f"run {run_dir.name!r} is already RUNNING (pid {d['pid']} on {d['host']}, "
                     f"started {d.get('started')}). Concurrent launches double-run items — "
                     f"wait for it, or pass --force if you are certain it is dead.")
        if not same_host:
            print(f"  WARNING: lock from another host ({d.get('host')}, pid {d.get('pid')}); "
                  f"cannot verify liveness. Taking it over.", flush=True)
        else:
            print(f"  stale lock from dead pid {d.get('pid')} — taking over", flush=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                                "started": datetime.now(timezone.utc).isoformat()}))
    atexit.register(lambda: lock.unlink(missing_ok=True))


class UsageTracker(BaseCallbackHandler):

    def __init__(self):
        self.reset()

    def reset(self):
        self.prompt = self.completion = self.total = self.cached = self.calls = 0

    def on_llm_end(self, response, **kw):
        out = (response.llm_output or {}) if hasattr(response, "llm_output") else {}
        u = out.get("token_usage") or out.get("usage") or {}
        if not u:
            for gen in (response.generations or [[]])[0]:
                info = getattr(gen, "message", None)
                meta = getattr(info, "usage_metadata", None) or {}
                if meta:
                    u = {"prompt_tokens": meta.get("input_tokens", 0),
                         "completion_tokens": meta.get("output_tokens", 0),
                         "total_tokens": meta.get("total_tokens", 0)}
                    break
        self.prompt += int(u.get("prompt_tokens", 0) or 0)
        self.completion += int(u.get("completion_tokens", 0) or 0)
        self.total += int(u.get("total_tokens", 0) or 0)
        det = u.get("prompt_tokens_details") or {}
        self.cached += int((det or {}).get("cached_tokens", 0) or 0)
        self.calls += 1


def render_prompt(it: dict) -> str:
    parts = [it["question"]]
    opts = it.get("options")
    if opts and opts not in ("None", "null"):
        if isinstance(opts, str):
            try:
                opts = json.loads(opts)
            except Exception:
                opts = [opts]
        if isinstance(opts, (list, tuple)):
            parts.append("Options: " + "; ".join(str(o) for o in opts))
    parts.append(_DIRECTIVE.get(it["style"], ""))
    return "\n".join(parts).rstrip("\n")


def parse_answer(text):
    if not text:
        return None
    m = list(_ANS.finditer(text))
    return m[-1].group(1).strip() if m else None


def count_calls(session_dir: Path):
    tp = session_dir / "trace.jsonl"
    n_tool = n_rag = 0
    if tp.exists():
        for line in tp.open():
            try:
                e = json.loads(line)
            except Exception:
                continue
            t = e.get("type")
            if t == "tool_result":
                n_tool += 1
            elif t == "rag":
                n_rag += 1
    return n_tool, n_rag


_local = threading.local()


def worker_ctx(cfg, model, endpoints):
    if getattr(_local, "app", None) is None:
        tracker = UsageTracker()
        llm = build_llm(cfg, model)
        llm.callbacks = [tracker]
        _local.tracker = tracker
        _local.app = build_graph(Ctx(llm, endpoints, cfg))
    return _local.app, _local.tracker


def _is_rate_limit(exc) -> bool:
    n = type(exc).__name__.lower()
    s = str(exc).lower()
    return "ratelimit" in n or "429" in s or "rate limit" in s


def _retry_after(exc, attempt: int) -> float:
    for attr in ("response", "http_response"):
        r = getattr(exc, attr, None)
        hdr = getattr(r, "headers", None) if r is not None else None
        if hdr:
            v = hdr.get("retry-after") or hdr.get("Retry-After")
            if v:
                try:
                    return float(v)
                except ValueError:
                    pass
    return min(60.0, (2 ** attempt) + random.uniform(0, 1.5))


def run_item(it, *, cfg, model, endpoints, run_dir, keep_inputs, max_retries=8):
    iid = it["item_id"]
    img = it.get("image_path")
    ct = it.get("content_type", "unknown")
    sdir = run_dir / "traces" / ct / iid
    if not img or not os.path.exists(img):
        return {"item_id": iid, "content_type": ct, "status": "skipped_missing_image",
                "image_path": img}

    sdir.mkdir(parents=True, exist_ok=True)
    app, tracker = worker_ctx(cfg, model, endpoints)
    prompt = render_prompt(it)
    state = {"session_id": iid, "session_dir": str(sdir), "user_text": prompt,
             "input_artifacts": [], "_attachments": [img], "messages": [],
             "user_modality": None}
    thread = {"configurable": {"thread_id": iid}}

    tracker.reset()
    t0 = time.time()
    answer = err = None
    throttles = 0
    for attempt in range(max_retries):
        try:
            app.invoke(state, config=thread)
            answer = app.get_state(thread).values.get("answer")
            break
        except BackendOffline as e:
            err = scrub_text("backend_offline: " + str(e))
            break
        except Exception as e:
            if _is_rate_limit(e) and attempt < max_retries - 1:
                throttles += 1
                time.sleep(_retry_after(e, attempt))
                tracker.reset()
                continue
            err = scrub_text(type(e).__name__ + ": " + str(e))[:300]
            break
    dt = round(time.time() - t0, 2)
    n_tool, n_rag = count_calls(sdir)

    if not keep_inputs:
        adir = sdir / "artifacts"
        if adir.is_dir():
            idx = adir.parent / "artifacts_index.json"
            keep = set()
            if idx.exists():
                try:
                    keep = {Path(v["path"]).name for v in json.loads(idx.read_text()).values()
                            if v.get("kind") != "input"}
                except Exception:
                    keep = set()
            for f in adir.iterdir():
                if f.is_file() and f.name not in keep and f.suffix.lower() != ".json":
                    try:
                        f.unlink()
                    except OSError:
                        pass

    return {"item_id": iid, "content_type": ct, "style": it["style"],
            "modality": it.get("modality_resolved"), "split": it.get("split"),
            "gold": it.get("answer"), "gold_raw": it.get("gold_raw"),
            "label_space": it.get("label_space"), "options": it.get("options"),
            "prompt": prompt, "final_answer": answer, "parsed_answer": parse_answer(answer),
            "prompt_tokens": tracker.prompt, "completion_tokens": tracker.completion,
            "total_tokens": tracker.total, "cached_tokens": tracker.cached,
            "n_llm_calls": tracker.calls, "n_tool_calls": n_tool, "n_rag_calls": n_rag,
            "wall_s": dt, "throttles": throttles,
            "trace_dir": str(sdir.relative_to(run_dir)), "error": err}


def execute(items, *, cfg, model, endpoints, run_dir, workers, keep_inputs, quiet=False):
    out = run_dir / "results.jsonl"
    lock = threading.Lock()
    done = 0
    t0 = time.time()
    agg = {"n": 0, "error": 0, "skipped": 0, "throttles": 0, "total_tokens": 0}
    with out.open("a") as rf, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_item, it, cfg=cfg, model=model, endpoints=endpoints,
                          run_dir=run_dir, keep_inputs=keep_inputs): it for it in items}
        for fut in as_completed(futs):
            row = fut.result()
            with lock:
                rf.write(json.dumps(row) + "\n")
                rf.flush()
                done += 1
                agg["n"] += 1
                agg["throttles"] += row.get("throttles", 0)
                agg["total_tokens"] += row.get("total_tokens", 0) or 0
                if row.get("status") == "skipped_missing_image":
                    agg["skipped"] += 1
                elif row.get("error"):
                    agg["error"] += 1
                if not quiet and (done % 25 == 0 or done == len(items)):
                    el = time.time() - t0
                    print(f"  [{done}/{len(items)}] {done/el*60:.1f} items/min  "
                          f"{agg['total_tokens']/el*60:,.0f} tok/min  "
                          f"err={agg['error']} skip={agg['skipped']} 429={agg['throttles']}",
                          flush=True)
    agg["wall_s"] = round(time.time() - t0, 1)
    agg["items_per_min"] = round(agg["n"] / agg["wall_s"] * 60, 2) if agg["wall_s"] else 0
    agg["tokens_per_min"] = round(agg["total_tokens"] / agg["wall_s"] * 60) if agg["wall_s"] else 0
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    ap.add_argument("--model", default="gpt-5.3")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run", default=None, help="run id; reuse the same id to RESUME")
    ap.add_argument("--force", action="store_true",
                    help="override a RUNNING.lock you are certain is dead")
    ap.add_argument("--keep-input-artifacts", action="store_true",
                    help="keep the copied input image in each trace dir (~25 GB per full run)")
    ap.add_argument("--ramp", action="store_true",
                    help="calibration: disjoint slices at 1/2/4/8/16 workers, report the ceiling")
    ap.add_argument("--ramp-size", type=int, default=40)
    ap.add_argument("--shuffle", action="store_true",
                    help="shuffle (seed 42) before --limit/--ramp. The file is grouped by cell, so "
                         "a head slice is one content type — and timings vary ~2x by content type "
                         "(segmentation routes to a SUBPROCESS; probes run in-process). Use this for "
                         "any calibration or partial run you intend to generalise from.")
    args = ap.parse_args()

    cfg = load_config()
    endpoints = Endpoints(cfg["registry_dir"])
    items = [json.loads(l) for l in args.items.open()]
    if args.shuffle or args.ramp:
        random.Random(42).shuffle(items)
    if args.limit:
        items = items[: args.limit]

    if args.ramp:
        run_id = args.run or ("ramp_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        run_dir = RUNS_ROOT / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"RAMP  model={args.model}  slice={args.ramp_size} items per level -> {run_dir}\n")
        rows, off = [], 0
        for n in (1, 2, 4, 8, 16):
            sl = items[off: off + args.ramp_size]
            off += args.ramp_size
            if not sl:
                break
            print(f"--- workers={n}")
            a = execute(sl, cfg=cfg, model=args.model, endpoints=endpoints, run_dir=run_dir,
                        workers=n, keep_inputs=args.keep_input_artifacts, quiet=True)
            a["workers"] = n
            rows.append(a)
            print(f"    {a['items_per_min']:.1f} items/min | {a['tokens_per_min']:,} tok/min "
                  f"| err {a['error']} | 429 {a['throttles']}", flush=True)
        (run_dir / "ramp.json").write_text(json.dumps(rows, indent=2))
        print(f"\n{'workers':>8}{'items/min':>12}{'tok/min':>14}{'429':>7}{'scaling':>10}")
        base = rows[0]["items_per_min"] or 1
        for r in rows:
            print(f"{r['workers']:>8}{r['items_per_min']:>12.1f}{r['tokens_per_min']:>14,}"
                  f"{r['throttles']:>7}{r['items_per_min']/base:>9.1f}x")
        best = max(rows, key=lambda r: r["items_per_min"])
        print(f"\nceiling ~{best['items_per_min']:.1f} items/min at {best['workers']} workers "
              f"({best['tokens_per_min']:,} tok/min)")
        print(f"=> 25,000 items ≈ {25000/best['items_per_min']/60:.1f} h")
        if best["throttles"]:
            print("   NOTE: 429s seen -> TPM quota is the binding constraint, not the pool")
        return 0

    run_id = args.run or (args.model.replace(".", "_") + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir = RUNS_ROOT / run_id
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    acquire_lock(run_dir, force=args.force)

    done_ids, retry_ids = set(), set()
    res = run_dir / "results.jsonl"
    if res.exists():
        for line in res.open():
            try:
                r = json.loads(line)
            except Exception:
                continue
            iid = r.get("item_id")
            if not iid:
                continue
            if r.get("error") or r.get("status") == "skipped_missing_image":
                retry_ids.add(iid); done_ids.discard(iid)
            else:
                done_ids.add(iid); retry_ids.discard(iid)
    todo = [it for it in items if it["item_id"] not in done_ids]
    if retry_ids:
        print(f"  re-queuing {len(retry_ids)} previously-errored item(s)", flush=True)

    (run_dir / "run_manifest.json").write_text(json.dumps({
        "run_id": run_id, "model": args.model, "workers": args.workers,
        "items_file": str(args.items), "n_items": len(items),
        "resumed_from": len(done_ids), "started_at": datetime.now(timezone.utc).isoformat(),
        "keep_input_artifacts": args.keep_input_artifacts,
    }, indent=2))

    print(f"run={run_id} model={args.model} workers={args.workers}")
    print(f"  {len(items)} items, {len(done_ids)} already done, {len(todo)} to run -> {run_dir}",
          flush=True)
    if not todo:
        print("  nothing to do."); return 0

    agg = execute(todo, cfg=cfg, model=args.model, endpoints=endpoints, run_dir=run_dir,
                  workers=args.workers, keep_inputs=args.keep_input_artifacts)
    (run_dir / "summary.json").write_text(json.dumps(
        {**agg, "run_id": run_id, "model": args.model, "workers": args.workers,
         "finished_at": datetime.now(timezone.utc).isoformat()}, indent=2))
    print(f"\ndone: {agg['n']} items in {agg['wall_s']}s  "
          f"({agg['items_per_min']} items/min, {agg['tokens_per_min']:,} tok/min)  "
          f"err={agg['error']} skip={agg['skipped']} 429={agg['throttles']}")
    return 0


_FORK_SRC = _os.path.expandvars("${EYEAI_ROOT}/evaluation/qa/evaluation/run_agent_eval.py")
_FORK_MD5 = "a07d4f5d714f0069afc7901289f37f18"


def _assert_fork_current():
    import hashlib
    try:
        got = hashlib.md5(open(_FORK_SRC, "rb").read()).hexdigest()
    except OSError:
        return
    if got != _FORK_MD5:
        raise SystemExit(
            f"FORK STALE: {_FORK_SRC} is now {got}, this fork was taken at {_FORK_MD5}.\n"
            "Re-fork and re-apply the two hunks (blank _DIRECTIVE; rstrip in render_prompt), "
            "then update _FORK_MD5.")


if __name__ == "__main__":
    _assert_fork_current()
    sys.exit(main())
