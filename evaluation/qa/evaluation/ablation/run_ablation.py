#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
ORCH = Path(_os.path.expandvars("${EYEAI_ROOT}/agent"))
for _p in (str(EVAL), str(ORCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agent.nodes as N
import run_agent_eval as R
from agent.tools import build_tools as _build_tools_full

ITEMS = EVAL.parent / "v1_selected" / "items.jsonl"
RAG_TOOL = "search_knowledge_base"


def load_map() -> dict:
    p = HERE / "tool_groups.json"
    if not p.exists():
        raise SystemExit("tool_groups.json missing — run `python tool_groups.py` first "
                         "(it validates the groups against the live registry).")
    return json.loads(p.read_text())


def make_build_tools(removed_names: set[str], drop_rag: bool):
    def _build(tool_defs, *, invoke_image, rag):
        kept = [d for d in tool_defs if d["tool_name"] not in removed_names]
        tools = _build_tools_full(kept, invoke_image=invoke_image, rag=rag)
        if drop_rag:
            tools = [t for t in tools if getattr(t, "name", "") != RAG_TOOL]
        return tools
    return _build


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True,
                    choices=["diagnosis_core", "diagnosis_panel", "grading", "progression", "systemic", "demographics",
                             "segmentation", "rag"])
    ap.add_argument("--model", default="gpt-5.3")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run", default=None, help="run id; defaults to loo_<group>_<model>")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N items")
    ap.add_argument("--nshards", type=int, default=1,
                    help="split the group's items across N parallel clients, each with its own "
                         "backend.")
    ap.add_argument("--shard", type=int, default=0, help="which shard, 0-based")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be removed and how many items, then stop")
    a = ap.parse_args()

    m = load_map()
    groups, content = m["groups"], m["group_content"]
    drop_rag = a.group == "rag"
    removed = set() if drop_rag else set(groups[a.group])

    cts = content[a.group]
    items = [json.loads(l) for l in ITEMS.open()]
    subset = items if cts is None else [i for i in items if i["content_type"] in cts]
    if a.limit:
        subset = subset[: a.limit]

    canonical = a.run or f"loo_{a.group}_{a.model.replace('.', '_')}"
    run_id = canonical
    if a.nshards > 1:
        done = set()
        for prev in sorted((EVAL / "runs").glob(f"{canonical}*/results.jsonl")):
            for line in prev.open():
                r = json.loads(line)
                if r.get("item_id") and not r.get("error"):
                    done.add(r["item_id"])
        todo = [i for i in subset if i["item_id"] not in done]
        subset = todo[a.shard::a.nshards]
        run_id = f"{canonical}_s{a.shard}"
        print(f"  SHARD {a.shard}/{a.nshards}: {len(done):,} already done in {canonical}, "
              f"{len(todo):,} owed -> this shard takes {len(subset):,}")

    sub_path = HERE / "items" / f"{run_id}.jsonl"
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.write_text("".join(json.dumps(i) + "\n" for i in subset))

    print(f"ABLATION  group={a.group}  run={run_id}")
    print(f"  removed: {len(removed) or 1} tool(s) — "
          f"{RAG_TOOL if drop_rag else ', '.join(sorted(removed))}")
    print(f"  evaluated on: {cts or 'ALL content types'}  ->  {len(subset):,} items")
    print(f"  items file: {sub_path}")
    if a.dry_run:
        return 0

    N.build_tools = make_build_tools(removed, drop_rag)

    sys.argv = ["run_agent_eval.py", "--model", a.model, "--items", str(sub_path),
                "--workers", str(a.workers), "--run", run_id]
    return R.main()


if __name__ == "__main__":
    raise SystemExit(main())
