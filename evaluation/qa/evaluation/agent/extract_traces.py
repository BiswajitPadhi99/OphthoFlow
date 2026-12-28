#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parents[1] / "runs" / "v1_gpt53_full"
OUT = Path(__file__).resolve().parent / "trace_summary.jsonl"

RAG_TOOL = "search_knowledge_base"


def summarize(trace_path):
    tools, rag, failed, ok_tools = [], 0, [], []
    gate_modality = gate_quality = None
    grounded = None
    n_llm_events = 0
    for line in open(trace_path):
        try:
            d = json.loads(line)
        except Exception:
            continue
        t = d.get("type")
        if t == "action":
            for a in d.get("action") or []:
                if a == RAG_TOOL:
                    rag += 1
                else:
                    tools.append(a)
        elif t == "tool_result":
            name = d.get("tool")
            if name == RAG_TOOL:
                continue
            res = d.get("result") or ""
            if '"error"' in res.lower():
                failed.append(name)
            else:
                ok_tools.append(name)
        elif t == "modality_detect":
            gate_modality = d.get("pred")
        elif t == "quality_gate":
            gate_quality = d.get("gradable")
        elif t == "refine_check":
            grounded = d.get("grounded")
        elif t in ("plan", "synthesize", "refine_check"):
            n_llm_events += 1
    return dict(tools_called=tools, tools_ok=ok_tools, tools_failed=failed,
                n_rag=rag, gate_modality=gate_modality, gate_quality=gate_quality,
                grounded=grounded, n_llm_events=n_llm_events)


def main():
    rows = {}
    for line in (RUN / "results.jsonl").open():
        r = json.loads(line)
        rows[r["item_id"]] = r
    n = miss = 0
    with OUT.open("w") as fh:
        for iid, r in rows.items():
            p = RUN / (r.get("trace_dir") or "") / "trace.jsonl"
            if not p.exists():
                miss += 1
                continue
            s = summarize(p)
            s["item_id"] = iid
            fh.write(json.dumps(s) + "\n")
            n += 1
            if n % 2500 == 0:
                print(f"  {n:,} traces", flush=True)
    print(f"wrote {OUT}  ({n:,} traces, {miss} missing)")


if __name__ == "__main__":
    main()
