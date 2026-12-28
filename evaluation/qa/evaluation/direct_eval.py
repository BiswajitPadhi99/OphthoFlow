#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..')))

import argparse
import base64
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
POOL = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, _os.path.expandvars("${EYEAI_ROOT}/agent"))

from agent.audit import scrub_text
from agent.config import load_config
from agent.llm import build_llm
from langchain_core.messages import HumanMessage, SystemMessage
from run_agent_eval import (UsageTracker, _is_rate_limit, _retry_after,
                            parse_answer, render_prompt)

ITEMS_FULL = POOL / "v1_selected" / "items.jsonl"
ITEMS_NONUKB = POOL / "v1_selected_nonukb" / "items.jsonl"

MAX_SIDE = 2048
_PASSTHROUGH = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def encode_image(path: Path):
    path = Path(path)
    mime = _PASSTHROUGH.get(path.suffix.lower())
    raw = path.read_bytes()
    if mime:
        from PIL import Image
        with Image.open(BytesIO(raw)) as im:
            w, h = im.size
        if max(w, h) <= MAX_SIDE:
            return f"data:{mime};base64,{base64.b64encode(raw).decode()}", f"raw {w}x{h}"
    from PIL import Image
    with Image.open(BytesIO(raw)) as im:
        w0, h0 = im.size
        grey = im.mode in ("L", "1", "I;16", "I")
        im = im.convert("L" if grey else "RGB")
        if max(im.size) > MAX_SIDE:
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        buf = BytesIO()
        if grey:
            im.save(buf, format="PNG")
            mime = "image/png"
        else:
            im.save(buf, format="JPEG", quality=95)
            mime = "image/jpeg"
        note = f"reencoded {w0}x{h0}->{im.size[0]}x{im.size[1]} {mime.split('/')[1]}"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}", note


_local = threading.local()


def worker_llm(cfg, model):
    if getattr(_local, "llm", None) is None:
        tracker = UsageTracker()
        llm = build_llm(cfg, model)
        llm.callbacks = [tracker]
        _local.llm, _local.tracker = llm, tracker
    return _local.llm, _local.tracker


_ANSWER_LINE = re.compile(r"^\s*ANSWER\s*:", re.IGNORECASE | re.MULTILINE)


def split_reasoning(text):
    if not text:
        return None
    m = list(_ANSWER_LINE.finditer(text))
    return (text[: m[-1].start()] if m else text).strip() or None


def run_item(it, *, cfg, model, system_prompt_sha, system_prompt, send_image, arm, run_id,
             deployment, max_retries=8):
    iid = it["item_id"]
    prompt = render_prompt(it)
    stamp = datetime.now(timezone.utc).isoformat()
    base = {"ts": stamp, "arm": arm, "run_id": run_id, "item_id": iid,
            "content_type": it.get("content_type"), "style": it["style"],
            "split": it.get("split"), "model": model, "deployment": deployment,
            "system_prompt_sha256": system_prompt_sha, "user_prompt": prompt,
            "gold": it.get("answer")}

    img_note = None
    content = prompt
    image_rec = None
    if send_image:
        img = it.get("image_path")
        if not img or not Path(img).exists():
            return ({"item_id": iid, "content_type": it.get("content_type"),
                     "status": "skipped_missing_image", "image_path": img},
                    {**base, "status": "skipped_missing_image", "image": {"path": img}})
        try:
            url, img_note = encode_image(img)
        except Exception as e:
            msg = scrub_text(type(e).__name__ + ": " + str(e))[:300]
            return ({"item_id": iid, "content_type": it.get("content_type"),
                     "status": "skipped_unreadable_image", "image_path": img, "error": msg},
                    {**base, "status": "skipped_unreadable_image",
                     "image": {"path": img}, "error": msg})
        image_rec = {"path": img, "note": img_note, "detail": "high",
                     "b64_chars": len(url)}
        content = [{"type": "image_url", "image_url": {"url": url, "detail": "high"}},
                   {"type": "text", "text": prompt}]

    llm, tracker = worker_llm(cfg, model)
    msgs = [SystemMessage(content=system_prompt), HumanMessage(content=content)]
    tracker.reset()
    t0 = time.time()
    answer = err = None
    throttles = attempts = 0
    for attempt in range(max_retries):
        attempts += 1
        try:
            answer = llm.invoke(msgs).content
            break
        except Exception as e:
            if _is_rate_limit(e) and attempt < max_retries - 1:
                throttles += 1
                time.sleep(_retry_after(e, attempt))
                tracker.reset()
                continue
            err = scrub_text(type(e).__name__ + ": " + str(e))[:300]
            break
    wall = round(time.time() - t0, 2)
    parsed = parse_answer(answer)
    usage = {"prompt": tracker.prompt, "completion": tracker.completion,
             "total": tracker.total, "cached": tracker.cached, "llm_calls": tracker.calls}

    row = {"item_id": iid, "content_type": it.get("content_type"), "style": it["style"],
           "modality": it.get("modality_resolved"), "split": it.get("split"),
           "gold": it.get("answer"), "gold_raw": it.get("gold_raw"),
           "label_space": it.get("label_space"), "options": it.get("options"),
           "prompt": prompt, "final_answer": answer, "parsed_answer": parsed,
           "prompt_tokens": tracker.prompt, "completion_tokens": tracker.completion,
           "total_tokens": tracker.total, "cached_tokens": tracker.cached,
           "n_llm_calls": tracker.calls, "n_tool_calls": 0, "n_rag_calls": 0,
           "wall_s": wall, "throttles": throttles, "image_note": img_note, "error": err}
    trace = {**base, "status": "error" if err else "ok", "image": image_rec,
             "response": answer, "reasoning": split_reasoning(answer),
             "parsed_answer": parsed, "usage": usage, "attempts": attempts,
             "throttles": throttles, "wall_s": wall, "error": err}
    return row, trace


def execute(items, *, cfg, model, system_prompt, send_image, run_dir, workers, arm, run_id,
            deployment, quiet=False):
    out = run_dir / "results.jsonl"
    tr = run_dir / "trace.jsonl"
    sha = hashlib.sha256(system_prompt.encode()).hexdigest()
    lock = threading.Lock()
    done = 0
    t0 = time.time()
    agg = {"n": 0, "error": 0, "skipped": 0, "throttles": 0, "total_tokens": 0, "no_answer": 0}
    with out.open("a") as rf, tr.open("a") as tf, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_item, it, cfg=cfg, model=model, system_prompt=system_prompt,
                          system_prompt_sha=sha, send_image=send_image, arm=arm,
                          run_id=run_id, deployment=deployment) for it in items]
        for fut in as_completed(futs):
            row, trace = fut.result()
            with lock:
                rf.write(json.dumps(row) + "\n")
                tf.write(json.dumps(trace) + "\n")
                rf.flush()
                tf.flush()
                done += 1
                agg["n"] += 1
                agg["throttles"] += row.get("throttles", 0)
                agg["total_tokens"] += row.get("total_tokens", 0) or 0
                if str(row.get("status", "")).startswith("skipped"):
                    agg["skipped"] += 1
                elif row.get("error"):
                    agg["error"] += 1
                elif not row.get("parsed_answer"):
                    agg["no_answer"] += 1
                if not quiet and (done % 50 == 0 or done == len(items)):
                    el = time.time() - t0
                    print(f"  [{done}/{len(items)}] {done/el*60:.1f} items/min  "
                          f"{agg['total_tokens']/el*60:,.0f} tok/min  err={agg['error']} "
                          f"skip={agg['skipped']} noans={agg['no_answer']} "
                          f"429={agg['throttles']}", flush=True)
    agg["wall_s"] = round(time.time() - t0, 1)
    agg["items_per_min"] = round(agg["n"] / agg["wall_s"] * 60, 2) if agg["wall_s"] else 0
    return agg


def main(arm: str, arm_dir: Path, default_items: Path, send_image: bool, argv=None):
    ap = argparse.ArgumentParser(
        description=f"{arm} arm — one tool-free LLM call per QA item",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, default=default_items)
    ap.add_argument("--model", default="gpt-5.3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run", default=None, help="run id; reuse the same id to RESUME")
    ap.add_argument("--shuffle", action="store_true",
                    help="shuffle (seed 42) before --limit. items.jsonl is grouped by cell, so a "
                         "head slice is one content type — use this for any partial run you mean "
                         "to generalise from")
    args = ap.parse_args(argv)

    system_prompt = (arm_dir / "system_prompt.txt").read_text().strip()
    cfg = load_config()
    items = [json.loads(l) for l in args.items.open()]
    if args.shuffle:
        random.Random(42).shuffle(items)
    if args.limit:
        items = items[: args.limit]

    run_id = args.run or f"{arm}_{args.model.replace('.', '_')}_" + \
        datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = arm_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "system_prompt.txt").write_text(system_prompt + "\n")

    done_ids = set()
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
            if r.get("error") or str(r.get("status", "")).startswith("skipped"):
                done_ids.discard(iid)
            else:
                done_ids.add(iid)
    todo = [it for it in items if it["item_id"] not in done_ids]

    (run_dir / "run_manifest.json").write_text(json.dumps({
        "arm": arm, "run_id": run_id, "model": args.model,
        "deployment": cfg["models"][args.model]["deployment"],
        "sends_image": send_image, "workers": args.workers,
        "items_file": str(args.items), "n_items": len(items), "resumed_from": len(done_ids),
        "system_prompt_file": str(arm_dir / "system_prompt.txt"),
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "temperature": getattr(build_llm(cfg, args.model), "temperature", None),
        "max_image_side": MAX_SIDE if send_image else None,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))

    print(f"arm={arm} run={run_id} model={args.model} workers={args.workers} image={send_image}")
    print(f"  {len(items)} items, {len(done_ids)} already done, {len(todo)} to run -> {run_dir}",
          flush=True)
    if not todo:
        print("  nothing to do.")
        return 0

    agg = execute(todo, cfg=cfg, model=args.model, system_prompt=system_prompt,
                  send_image=send_image, run_dir=run_dir, workers=args.workers, arm=arm,
                  run_id=run_id, deployment=cfg["models"][args.model]["deployment"])
    (run_dir / "summary.json").write_text(json.dumps(
        {**agg, "arm": arm, "run_id": run_id, "model": args.model,
         "finished_at": datetime.now(timezone.utc).isoformat()}, indent=2))
    print(f"\ndone: {agg['n']} items in {agg['wall_s']}s ({agg['items_per_min']} items/min)  "
          f"err={agg['error']} skip={agg['skipped']} noans={agg['no_answer']} "
          f"429={agg['throttles']}")
    return 0
