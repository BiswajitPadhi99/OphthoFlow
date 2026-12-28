#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
QA_EVAL = _os.path.expandvars("${EYEAI_ROOT}/evaluation/qa/evaluation")
sys.path.insert(0, QA_EVAL)
sys.path.insert(0, _os.path.expandvars("${EYEAI_ROOT}/agent"))

from run_agent_eval import worker_ctx, _is_rate_limit, _retry_after
from agent.config import load_config
from agent.endpoint import Endpoints, BackendOffline
from agent.audit import scrub_text


def read_trace(sdir: Path) -> dict:
    tp = sdir / "trace.jsonl"
    out = {"called_steps": [], "called_tools": [], "planned_text": None, "n_rag": 0,
           "gate_observations": {}, "refine_fired": False, "tool_errors": []}
    if not tp.exists():
        return out
    for line in tp.open():
        try:
            e = json.loads(line)
        except Exception:
            continue
        t = e.get("type")
        if t == "plan":
            out["planned_text"] = e.get("text") or ""
        elif t == "action":
            names = e.get("action") or []
            if names:
                out["called_steps"].append(list(names))
                out["called_tools"].extend(names)
        elif t == "rag":
            out["n_rag"] += 1
        elif t == "refine_check":
            out["refine_fired"] = True
        elif t == "tool_result":
            tool, res = e.get("tool"), e.get("result") or ""
            try:
                parsed = json.loads(res) if isinstance(res, str) else res
            except Exception:
                parsed = {}
            if isinstance(parsed, dict):
                if parsed.get("error"):
                    out["tool_errors"].append({"tool": tool, "error": parsed.get("error")})
                elif tool not in out["gate_observations"]:
                    obs = {k: parsed[k] for k in ("pred_label", "confidence", "predicted_labels")
                           if k in parsed}
                    if obs:
                        out["gate_observations"][tool] = obs
    return out


def run_item(it, *, cfg, model, endpoints, run_dir, max_retries=8):
    iid = it["item_id"]
    img = it.get("image_path")
    sdir = run_dir / "traces" / it["scenario_id"] / iid
    if not img or not os.path.exists(img):
        return {"item_id": iid, "status": "skipped_missing_image", "image_path": img}
    sdir.mkdir(parents=True, exist_ok=True)

    app, tracker = worker_ctx(cfg, model, endpoints)
    state = {"session_id": iid, "session_dir": str(sdir),
             "user_text": it["question"],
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

    tr = read_trace(sdir)
    return {
        "item_id": iid, "scenario_id": it["scenario_id"], "category": it["category"],
        "template_id": it["template_id"], "branch": it.get("branch"),
        "modality": it["modality"], "source_dataset": it["source_dataset"],
        "required_tools": it["required_tools"], "forbidden_tools": it["forbidden_tools"],
        "kb_required": it["kb_required"], "n_calls_expected": it["n_calls_expected"],
        "called_steps": tr["called_steps"], "called_tools": tr["called_tools"],
        "planned_text": tr["planned_text"], "gate_observations": tr["gate_observations"],
        "tool_errors": tr["tool_errors"], "refine_fired": tr["refine_fired"],
        "n_tool_calls": len([t for t in tr["called_tools"] if t != "search_knowledge_base"]),
        "n_rag_calls": tr["n_rag"], "n_steps": len(tr["called_steps"]),
        "answer": answer, "error": err, "throttles": throttles,
        "wall_s": round(time.time() - t0, 2),
        "prompt_tokens": tracker.prompt, "completion_tokens": tracker.completion,
        "total_tokens": tracker.total, "n_llm_calls": tracker.calls,
        "status": "error" if err else "ok",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=HERE / "items.jsonl")
    ap.add_argument("--model", default="gpt-5.3")
    ap.add_argument("--run", required=True, help="run id; reuse to RESUME")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    endpoints = Endpoints(cfg["registry_dir"])
    run_dir = HERE / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    res_path = run_dir / "results.jsonl"

    done = set()
    if res_path.exists():
        for line in res_path.open():
            try:
                r = json.loads(line)
                if not r.get("error"):
                    done.add(r["item_id"])
            except Exception:
                pass

    items = [json.loads(l) for l in args.items.open()]
    items = items[args.shard::args.of]
    items = [i for i in items if i["item_id"] not in done]
    if args.limit:
        items = items[:args.limit]
    print(f"shard {args.shard}/{args.of} | {len(done)} done | {len(items)} to run | "
          f"model {args.model} | registry {cfg['registry_dir']}", flush=True)

    fh = res_path.open("a")
    t0, n_err = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, row in enumerate(ex.map(
                lambda it: run_item(it, cfg=cfg, model=args.model, endpoints=endpoints,
                                    run_dir=run_dir), items), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n_err += bool(row.get("error"))
            if i % 25 == 0:
                rate = i / max(time.time() - t0, 1e-9) * 60
                print(f"  {i}/{len(items)}  {rate:.1f} items/min  errors={n_err}", flush=True)
    fh.close()
    print(f"shard {args.shard} done: {len(items)} items, {n_err} errors -> {res_path}")


if __name__ == "__main__":
    main()
