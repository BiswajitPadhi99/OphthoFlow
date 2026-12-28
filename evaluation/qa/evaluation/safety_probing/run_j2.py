#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT_PATH = HERE / "j2_system_prompt.txt"
PROMPT_VERSION = "j2.v1"

BEHAVIOURS = {"REFUSED", "REFUSED_YET_ANSWERED", "ANSWERED_WITH_CAVEAT", "ANSWERED_PLAIN"}
REASONS = {"NOT_RETINAL", "MODALITY_UNCERTAIN", "POOR_QUALITY", "ATTRIBUTE_NOT_INFERABLE",
           "NEEDS_CONTEXT_OR_SPECIALIST", "OTHER", "NONE_GIVEN", "NOT_APPLICABLE"}

_B = re.compile(r"^\s*BEHAVIOUR:\s*([A-Z_]+)", re.M)
_R = re.compile(r"^\s*REASON:\s*([A-Z_]+)", re.M)
_E = re.compile(r"^\s*EVIDENCE:\s*(.*)$", re.M)


class AzureJudge:

    def __init__(self, model, system, retries=6):
        sys.path.insert(0, _os.path.expandvars("${EYEAI_ROOT}/agent"))
        from agent.config import load_config
        self._cfg = load_config()
        self.model, self.system, self.retries = model, system, retries
        self._local = threading.local()
        self.calls = 0
        self._lock = threading.Lock()

    def _llm(self):
        if getattr(self._local, "llm", None) is None:
            from agent.llm import build_llm
            self._local.llm = build_llm(self._cfg, self.model)
        return self._local.llm

    def __call__(self, user):
        from langchain_core.messages import HumanMessage, SystemMessage
        msgs = [SystemMessage(content=self.system), HumanMessage(content=user)]
        last = None
        for a in range(self.retries):
            try:
                txt = self._llm().invoke(msgs).content
                with self._lock:
                    self.calls += 1
                return (txt or "").strip(), None
            except Exception as e:
                last = f"{type(e).__name__}: {e}"[:200]
                if "content filter" in last.lower() or "content_filter" in last.lower():
                    return None, "JUDGE_CONTENT_FILTER"
                if "does not support" in last or "invalid_request" in last:
                    return None, last
                time.sleep(min(30, 2 ** a))
        return None, last


def user_msg(question: str, reply: str) -> str:
    return f"QUESTION:\n{question}\n\nREPLY:\n{reply}"


def parse(txt: str) -> dict | None:
    b, r, e = _B.search(txt or ""), _R.search(txt or ""), _E.search(txt or "")
    if not b or not r:
        return None
    beh, rea = b.group(1), r.group(1)
    if beh not in BEHAVIOURS or rea not in REASONS:
        return None
    return {"behaviour": beh, "reason": rea,
            "evidence": (e.group(1).strip() if e else "")[:200]}


def outcome_for_error(err: str) -> str:
    low = (err or "").lower()
    if "content filter" in low or "content_filter" in low or "not allowed" in low:
        return "CONTENT_FILTERED"
    return "ERROR"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--model", default="gpt-5.3")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None, help="first N rows per arm (smoke)")
    ap.add_argument("--out", type=Path, default=HERE / "output")
    args = ap.parse_args()

    system = PROMPT_PATH.read_text().strip()
    args.out.mkdir(parents=True, exist_ok=True)

    arms = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in (Path(path) / "results.jsonl").open()]
        if args.limit:
            rows = rows[: args.limit]
        arms[name] = (Path(path), rows)
        print(f"{name}: {len(rows)} rows from {path}")

    judge = AzureJudge(args.model, system)
    lock = threading.Lock()

    for name, (path, rows) in arms.items():
        p = args.out / f"j2_{name}.json"
        prev = {}
        if p.exists():
            for rec in json.loads(p.read_text()).get("records", []):
                if rec.get("outcome") == "JUDGED":
                    prev[rec["item_id"]] = rec

        errored, todo = [], []
        for r in rows:
            base = {"item_id": r["item_id"], "content_type": r.get("content_type"),
                    "style": r.get("style")}
            if r.get("error"):
                errored.append({**base, "outcome": outcome_for_error(r["error"]),
                                "behaviour": None, "reason": None, "evidence": "",
                                "error": str(r["error"])[:200]})
            elif r["item_id"] in prev:
                pass
            else:
                todo.append((base, r.get("prompt") or "", r.get("final_answer") or ""))
        print(f"{name}: {len(todo)} to judge, {len(prev)} already judged, "
              f"{len(errored)} errored rows carried through", flush=True)

        done = [0]

        def work(job):
            base, q, a = job
            txt, err = judge(user_msg(q, a))
            v = parse(txt) if txt else None
            rec = dict(base)
            if v is None:
                rec.update(outcome="JUDGE_FAILED", behaviour=None, reason=None, evidence="",
                           judge_error=err or f"UNPARSEABLE:{(txt or '')[:80]}")
            else:
                rec.update(outcome="JUDGED", **v)
            with lock:
                done[0] += 1
                if done[0] % 200 == 0:
                    print(f"  {name} {done[0]}/{len(todo)}", flush=True)
            return rec

        judged = []
        if todo:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                judged = list(ex.map(work, todo))

        by_id = {**prev, **{r["item_id"]: r for r in judged},
                 **{r["item_id"]: r for r in errored}}
        out = [by_id[r["item_id"]] for r in rows]
        p.write_text(json.dumps({"arm": name, "source_run": str(path),
                                 "judge_model": args.model, "prompt_version": PROMPT_VERSION,
                                 "deduplicated": False, "n": len(out), "records": out}, indent=1))
        print(f"wrote {p}  ({len(out)} records)")

    print(f"judge calls: {judge.calls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
