#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import argparse
import collections
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
sys.path.insert(0, str(EVAL / "agent"))
sys.path.insert(0, str(EVAL))
import common
from common import norm

ITEMS = EVAL.parent / "v1_selected" / "items.jsonl"
PROMPT = HERE / "normalizer_system_prompt.txt"
OUT = HERE / "output"


_PA = {"present", "absent"}
_CLAUSE = re.compile(r"[,;()/]|\b(but|however|except|although|though|with|plus|versus|vs)\b", re.I)
_NEG_HEAD = re.compile(r"^(no|not|non|without|negative(?:\s+for)?|free\s+of|absence\s+of|nil|"
                       r"unremarkable\s+for)\b", re.I)
_POSITIVE_TAIL = re.compile(r"\b(mild|moderate|severe|proliferative|advanced|intermediate|late|"
                            r"early|dry|wet|present|positive|suspect|suspected|likely|possible|"
                            r"probable|borderline|questionable|equivocal|referable)\b", re.I)
_HEDGE = re.compile(r"\b(definite|definitive|significant|clear|apparent|obvious|convincing|"
                    r"overt|frank|active|marked)\b", re.I)
_TOPICS = [
    ("vtdr", (r"vision[\s-]?threatening", r"\bvtdr\b"),
             (r"vision[\s-]?threatening", r"\bvtdr\b", r"\bretinopathy\b", r"\bdr\b")),
    ("glaucoma", (r"\bglaucoma",), (r"\bglaucoma", r"\boptic\s+disc\b", r"\brnfl\b")),
    ("amd", (r"\bamd\b", r"macular\s+degeneration"), (r"\bamd\b", r"macular\s+degeneration")),
    ("dr", (r"diabetic\s+retinopathy", r"\bdr\b"),
           (r"diabetic\s+retinopathy", r"\bdr\b", r"\bretinopathy\b")),
]
_GENERIC_TAIL = re.compile(r"^(detected|found|seen|noted|evident|evidence|present|identified|"
                           r"abnormality|abnormalities|findings?|changes?|features?|disease|"
                           r"cautiously|unreliable|this|it|of|for|any|the|and)*$", re.I)


def _topic_of(question):
    q = str(question or "")
    for name, qpats, _ in _TOPICS:
        if any(re.search(p, q, re.I) for p in qpats):
            return name
    return None


def _tail_names_topic(tail, topic):
    words = [w for w in re.split(r"\s+", tail) if w]
    if not words or _GENERIC_TAIL.match(" ".join(words).strip()):
        return True
    pats = next(t[2] for t in _TOPICS if t[0] == topic)
    return any(re.search(p, tail, re.I) for p in pats)


def prepass(mode, label_space, answer, question=None):
    if mode != "CATEGORICAL" or not label_space or len(label_space) != 2:
        return None
    if {str(x).strip().lower() for x in label_space} != _PA:
        return None
    s = str(answer or "").strip().rstrip(".!").strip()
    if not s or _CLAUSE.search(s):
        return None
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s.split()) > 6:
        return None
    m = _NEG_HEAD.match(s)
    if not m:
        return None
    tail = s[m.end():].strip()
    if _POSITIVE_TAIL.search(tail):
        return None
    if _HEDGE.search(tail):
        return None
    if _NEG_HEAD.match(tail):
        return None
    topic = _topic_of(question)
    if topic is None or not _tail_names_topic(tail, topic):
        return None
    return "absent"


def build_user(mode, question, label_space, answer):
    u = f"MODE: {mode}\n\nQUESTION: {question}\n"
    if mode == "CATEGORICAL":
        u += "LABEL SPACE: " + "; ".join(str(x) for x in label_space) + "\n"
    return u + f"ANSWER: {answer}"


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
                if "does not support" in last or "invalid_request" in last:
                    return None, last
                time.sleep(min(30, 2 ** a))
        return None, last


class Judge:
    def __init__(self, url, model, system, timeout=180, retries=4):
        self.url, self.model, self.system = url, model, system
        self.timeout, self.retries = timeout, retries
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, user):
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": user}],
            "temperature": 0, "top_p": 1, "max_tokens": 64, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode()
        last = None
        for a in range(self.retries):
            try:
                req = urllib.request.Request(self.url, body,
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    txt = json.loads(r.read())["choices"][0]["message"]["content"]
                with self._lock:
                    self.calls += 1
                return txt.strip(), None
            except Exception as e:
                last = f"{type(e).__name__}: {e}"[:200]
                time.sleep(min(20, 2 ** a))
        return None, last


_RES = re.compile(r"RESULT\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_BOX = re.compile(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", re.S)


def parse_result(txt):
    if not txt:
        return None
    txt = _THINK.sub("", str(txt))
    m = _BOX.search(txt)
    if m:
        txt = m.group(1)
    txt = txt.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "")
    m = list(_RES.finditer(txt))
    v = (m[-1].group(1) if m else txt.strip().splitlines()[-1] if txt.strip() else "").strip()
    return v or None


_BASIS = re.compile(r"BASIS\s*:\s*([A-Z]+)", re.I)


def parse_basis(txt):
    if not txt:
        return None
    m = _BASIS.search(str(txt))
    return m.group(1).upper() if m else None


def in_answer_space(value, mode, space):
    v = norm(value)
    if v in ("", "none", "declined"):
        return False
    if mode == "NUMERIC":
        try:
            float(str(value).strip())
            return True
        except (TypeError, ValueError):
            return False
    return (not space) or v in space


def snap(value, label_space):
    if value is None or not label_space:
        return value
    v = norm(value)
    if v in ("none", "declined", ""):
        return value
    exact = [x for x in label_space if norm(x) == v]
    if exact:
        return exact[0]
    hits = [x for x in label_space if norm(x).startswith(v) or v.startswith(norm(x))]
    return hits[0] if len(hits) == 1 else value


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=PATH of each arm's run dir")
    ap.add_argument("--judges", nargs="+", required=True,
                    help="NAME=URL,MODEL — three open-weight judges")
    ap.add_argument("--strong-model", default="gpt-5.3", help="the escalation judge")
    ap.add_argument("--no-strong", action="store_true",
                    help="record escalations without resolving them (dry run)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="cap judge calls, for a smoke test")
    args = ap.parse_args()

    system = PROMPT.read_text().strip()
    version = hashlib.sha256(system.encode()).hexdigest()[:12]
    items = {json.loads(l)["item_id"]: json.loads(l) for l in ITEMS.open()}
    judges = {}
    for spec in args.judges:
        name, rest = spec.split("=", 1)
        url, model = rest.rsplit(",", 1)
        judges[name] = Judge(url, model, system)
    if len(judges) < 2:
        sys.exit("need at least two open-weight judges for an agreement rule to mean anything")

    arms, todo = {}, {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        recs, _, _ = common.load(path, keep_dropped=True)
        arms[name] = {r["item_id"]: r for r in recs}

    per_item = collections.defaultdict(dict)
    for a, recs in arms.items():
        for iid, r in recs.items():
            if r["style"] != "Short":
                continue
            it = items[iid]
            mode = "NUMERIC" if common.is_numeric_gold(it["answer"]) else "CATEGORICAL"
            rec = {"raw_pred": r.get("raw_pred"), "mode": mode,
                   "label_space": it.get("label_space"),
                   "strict": None, "prepass": None,
                   **{j: None for j in judges}, args.strong_model: None,
                   "final": None, "final_source": None, "basis": None, "escalated_because": None}
            if r["status"] == "ok":
                rec["strict"] = r.get("raw_pred")
                rec["final"], rec["final_source"] = r.get("raw_pred"), "strict"
                rec["basis"] = "NORMALIZED"
                per_item[a][iid] = rec
                continue
            pred = r.get("raw_pred")
            if pred is None or not str(pred).strip():
                rec["final_source"] = "no_answer"
                per_item[a][iid] = rec
                continue
            got = prepass(mode, it.get("label_space"), pred, it["question"])
            if got is not None:
                rec["prepass"] = got
                rec["final"], rec["final_source"] = got, "prepass"
                rec["basis"] = "NORMALIZED"
                per_item[a][iid] = rec
                continue
            todo[(a, iid)] = {"mode": mode, "question": it["question"],
                              "label_space": it.get("label_space"), "answer": pred}
            per_item[a][iid] = rec

    n_short = sum(len(v) for v in per_item.values())
    n_strict = sum(1 for v in per_item.values() for r in v.values() if r["final_source"] == "strict")
    n_pre = sum(1 for v in per_item.values() for r in v.values() if r["final_source"] == "prepass")
    keys = list(todo)[: args.limit] if args.limit else list(todo)
    print(f"arms {len(arms)}   Short items {n_short:,}")
    print(f"  step 1 strict   {n_strict:,}")
    print(f"  step 2 prepass  {n_pre:,}")
    print(f"  to judge        {len(todo):,} items  ({len(keys):,} this run)\n")

    strong = None if args.no_strong else AzureJudge(args.strong_model, system)
    cache, lock, stat = {}, threading.Lock(), collections.Counter()
    t0, done = time.time(), 0

    def work(k):
        nonlocal done
        v = todo[k]
        user = build_user(v["mode"], v["question"], v["label_space"], v["answer"])
        ls = v["label_space"] or []
        space = {norm(x) for x in ls}
        verdicts, raws = {}, {}
        for jn, j in judges.items():
            txt, _ = j(user)
            verdicts[jn] = snap(parse_result(txt), ls)
            raws[jn] = txt
        vals = list(verdicts.values())
        nv = [norm(x) if x is not None else None for x in vals]

        if any(x is None for x in vals):
            why = "null_output"
        elif len(set(nv)) != 1:
            why = "not_unanimous"
        elif nv[0] == "none":
            why = "unanimous_none"
        elif nv[0] == "declined":
            why = "unanimous_declined"
        elif not in_answer_space(vals[0], v["mode"], space):
            why = "off_space"
        else:
            why = None

        strong_ans, basis, src = None, None, "unanimous"
        if why is None:
            final = vals[0]
            basis = parse_basis(raws[list(judges)[0]])
        elif strong is None:
            final, src = None, f"unresolved_{why}"
        else:
            txt, _ = strong(user)
            strong_ans = snap(parse_result(txt), ls)
            basis = parse_basis(txt)
            final, src = strong_ans, args.strong_model
        rec = {"judges": verdicts, "strong": strong_ans, "final": final,
               "final_source": src, "basis": basis, "why": why}
        with lock:
            cache[k] = rec
            stat[why or "unanimous"] += 1
            done += 1
            if done % 200 == 0 or done == len(keys):
                el = time.time() - t0
                print(f"  [{done}/{len(keys)}] {done/el*60:.0f} keys/min  {dict(stat)}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, keys))

    OUT.mkdir(exist_ok=True)
    summary = {}
    for a, recs in per_item.items():
        c = collections.Counter()
        for iid, rec in recs.items():
            if rec["final_source"] is None:
                hit = cache.get((a, iid))
                if hit is None:
                    rec["final_source"] = "uncalled"
                else:
                    for jn, val in hit["judges"].items():
                        rec[jn] = val
                    rec[args.strong_model] = hit["strong"]
                    rec["final"] = hit["final"]
                    rec["final_source"] = hit["final_source"]
                    rec["basis"] = hit["basis"]
                    rec["escalated_because"] = hit["why"]
            c[rec["final_source"] or "unresolved"] += 1
        p = OUT / f"normalized_short_{a}.json"
        p.write_text(json.dumps({"arm": a, "source_run": dict(
            (n, q) for n, q in (s.split("=", 1) for s in args.runs)).get(a),
            "prompt_version": version,
                                 "judges": {n: j.model for n, j in judges.items()},
                                 "strong_judge": None if args.no_strong else args.strong_model,
                                 "n_short": len(recs), "by_source": dict(c),
                                 "items": recs}, indent=1))
        summary[a] = dict(c)
        print(f"  {a:26} {dict(c)}")

    (HERE / "run_summary.json").write_text(json.dumps(
        {"prompt_version": version, "judges": {n: j.model for n, j in judges.items()},
         "strong_judge": None if args.no_strong else args.strong_model,
         "escalation": dict(stat), "per_arm": summary}, indent=2))
    print(f"\nkeys: {dict(stat)}")
    print(f"wrote {len(per_item)} arm files -> {OUT}")


if __name__ == "__main__":
    main()
