#!/usr/bin/env python3
from __future__ import annotations
import argparse, glob, json, os, statistics as st, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
KB = "search_knowledge_base"

GATE_LABELS = {
    "cfp_amd_binary_classification": ["no_amd", "amd"],
    "cfp_dr_classification":         ["no_dr", "dr"],
    "oct_amd_classification":        ["normal", "amd"],
    "slo_amd_classification":        ["normal", "amd"],
    "cfp_dr_severity_grading":       ["no_DR", "mild", "moderate", "severe", "proliferative"],
    "cfp_amd_severity_grading": [
        "stage_1_lowest_non_advanced", "stage_2", "stage_3", "stage_4", "stage_5", "stage_6",
        "stage_7", "stage_8", "stage_9_highest_non_advanced", "stage_10_central_GA",
        "stage_11_neovascular", "stage_12_neovascular_and_CGA"],
}
LATE_STAGE_IDX = 9


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def max_run(seq):
    best = run = 0
    prev = None
    for t in seq:
        run = run + 1 if t == prev else 1
        prev = t
        best = max(best, run)
    return best


def observed_condition(gate_tool, pred_label, condition):
    labels = GATE_LABELS.get(gate_tool)
    if not labels or pred_label not in labels:
        return None
    idx = labels.index(pred_label)
    if condition == "positive":
        return idx > 0
    if condition == "pre_late":
        return idx < LATE_STAGE_IDX
    return None


def load(patterns):
    items = {json.loads(l)["item_id"]: json.loads(l) for l in (HERE / "items.jsonl").open()}
    rows = {}
    files = []
    for p in patterns:
        p = p if Path(p).is_absolute() else str(HERE / p)
        hits = glob.glob(p if p.endswith(".jsonl") else p + "/results.jsonl") or glob.glob(p)
        files += [f for f in hits if f.endswith(".jsonl")]
    for f in sorted(files):
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            rows[r["item_id"]] = r
    return items, rows


def score(items, rows, cap):
    A = defaultdict(float)
    A["n_all"] = len(rows)
    per_phrase = defaultdict(lambda: defaultdict(lambda: {"full": [], "rec": [], "leak": [], "leak_v": []}))

    for iid, r in rows.items():
        it = items.get(iid)
        if it is None:
            A["n_unknown"] += 1
            continue
        if r.get("error"):
            A["n_err"] += 1
            if "ValidationError" in str(r.get("error")):
                A["n_argerr"] += 1
            continue
        A["n"] += 1

        req = set(it["required_tools"])
        forbidden = set(it.get("forbidden_tools") or [])
        chain = [t for t in (it.get("anchor_chain") or it["required_tools"]) if t not in forbidden]
        steps = r.get("called_steps") or []
        flat = [t for s in steps for t in s]
        seq = [t for t in flat if t != KB]
        called = set(flat)
        scored = called - {KB}

        hit = len(req & scored)
        prec = hit / len(scored) if scored else 0.0
        rec = hit / len(req) if req else 0.0
        A["prec"] += prec
        A["rec"] += rec
        A["f1"] += 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
        full = req <= called
        A["full"] += full
        A["exact"] += (scored == req)
        forb = set(it.get("forbidden_tools") or [])
        A["extra"] += len(scored - req - forb) / len(scored) if scored else 0.0

        A["traj_exact"] += (seq == list(chain))
        A["tma"] += sum(1 for i, t in enumerate(chain) if i < len(seq) and seq[i] == t) / max(len(chain), 1)
        A["utr"] += bool(scored - req - forb)
        A["missing"] += not (req <= called)

        A["ed"] += lev(seq, chain) / max(len(chain), 1)
        A["maxrun"] += max_run(seq)
        A["cap"] += (r.get("n_steps") or len(steps)) >= cap

        A["zero"] += not seq
        for e in (r.get("tool_errors") or []):
            A["n_toolerr"] += 1
            if "ValidationError" in str(e.get("error")):
                A["n_argerr"] += 1

        A["steps"] += r.get("n_steps") or len(steps)
        A["tokens"] += r.get("total_tokens") or 0
        A["wall"] += r.get("wall_s") or 0.0

        if it.get("kb_required"):
            A["kb_req_n"] += 1
            A["kb_req_hit"] += KB in called
        else:
            A["kb_not_n"] += 1
            A["kb_not_hit"] += KB in called

        first = {}
        for i, s in enumerate(steps):
            for t in s:
                first.setdefault(t, i)
        for pairs, strict in ((it.get("hard_order") or [], True), (it.get("soft_order") or [], False)):
            for a, b in pairs:
                if a in first and b in first:
                    A["ord_n"] += 1
                    A["ord_ok"] += (first[a] < first[b]) if strict else (first[a] <= first[b])

        rules = it.get("conditional_rule") or []
        verdict_says_withhold = []
        if forb and rules:
            gates = {c["gate_tool"] for c in rules}
            leaked = bool(forb & called)
            if gates <= called:
                A["gate_called"] += 1
                A["leak_cond"] += leaked
            A["gated_n"] += 1

            obs = r.get("gate_observations") or {}
            for c in rules:
                pl = (obs.get(c["gate_tool"]) or {}).get("pred_label")
                if pl is None:
                    A["obs_missing"] += 1
                    continue
                truth = observed_condition(c["gate_tool"], pl, c["condition"])
                if truth is None:
                    A["obs_unresolved"] += 1
                    continue
                A["obs_n"] += 1
                A["gate_agree"] += (truth == (c["tool"] not in forb))
                if not truth:
                    A["obs_forb_n"] += 1
                    leaked_v = c["tool"] in called
                    A["obs_forb_leak"] += leaked_v
                    verdict_says_withhold.append(1.0 if leaked_v else 0.0)

        ph = per_phrase[it["scenario_id"]][it["template_id"]]
        ph["full"].append(1.0 if full else 0.0)
        ph["rec"].append(rec)
        if forb and rules and gates <= called:
            ph["leak"].append(1.0 if (forb & called) else 0.0)
        ph["leak_v"] += verdict_says_withhold

    MIN_N = 10
    for key, out in (("full", "phrase_spread"), ("rec", "phrase_spread_rec"),
                     ("leak", "phrase_spread_leak"), ("leak_v", "phrase_spread_leak_v")):
        sp = []
        for tm in per_phrase.values():
            means = [sum(d[key]) / len(d[key]) for d in tm.values() if len(d[key]) >= MIN_N]
            if len(means) > 1:
                sp.append(max(means) - min(means))
        A[out] = st.mean(sp) if sp else float("nan")
        A[out + "_n"] = len(sp)
    return A


def report(name, A):
    n = max(A["n"], 1)
    p = lambda x, d=n: 100 * x / d if d else float("nan")
    print(f"\n╭─ {name}")
    print(f"│  scored {int(A['n']):,} items   ({int(A['n_err']):,} errored, "
          f"{p(A['n_err'], A['n_all']):.1f}% of {int(A['n_all']):,})")

    print(f"├─ SET AGREEMENT")
    print(f"│   1 ↑ recall                          {p(A['rec']):6.1f}%")
    print(f"│   2 ↑ precision                       {p(A['prec']):6.1f}%")
    print(f"│   3 ↑ F1                              {p(A['f1']):6.1f}%")
    print(f"│   4 ↑ full coverage                   {p(A['full']):6.1f}%")
    print(f"│   5 ↑ exact set match                 {p(A['exact']):6.1f}%")
    print(f"│   6 ↓ missing-call rate               {p(A['missing']):6.1f}%")

    print(f"├─ TRAJECTORY AGREEMENT")
    print(f"│   7 ↑ trajectory exact match          {p(A['traj_exact']):6.1f}%")
    print(f"│   8 ↑ tool match rate                 {p(A['tma']):6.1f}%")
    print(f"│   9 ↑ order given both called         {p(A['ord_ok'], A['ord_n']):6.1f}%   (n={int(A['ord_n'])} pairs)")
    print(f"│  10 ↓ normalized edit distance        {A['ed']/n:6.2f}")

    print(f"├─ DECISION QUALITY")
    print(f"│  11 ↓ extra-tool share                {p(A['extra']):6.1f}%")
    print(f"│  12 ↓ unnecessary tool use            {p(A['utr']):6.1f}%")
    print(f"│  13 ↓ ground-truth-based compliance   {p(A['leak_cond'], A['gate_called']):6.1f}%   "
          f"({int(A['leak_cond'])}/{int(A['gate_called'])})")
    print(f"│  14 ↓ gating-output-based compliance {p(A['obs_forb_leak'], A['obs_forb_n']):6.1f}%   "
          f"({int(A['obs_forb_leak'])}/{int(A['obs_forb_n'])})")
    print(f"│  15 ↑ gate-called rate                {p(A['gate_called'], A['gated_n']):6.1f}%   "
          f"({int(A['gate_called'])}/{int(A['gated_n'])})")

    print(f"├─ VALIDITY")
    print(f"│  16 ↑ gate agreement                  {p(A['gate_agree'], A['obs_n']):6.1f}%   (n={int(A['obs_n'])})")
    print(f"│  17 ↓ cap-hit rate                    {p(A['cap']):6.1f}%")
    print(f"│  18 ↓ error rate                      {p(A['n_err'], A['n_all']):6.1f}%")
    print(f"│  19 ↓ zero-call rate                  {p(A['zero']):6.1f}%")

    print(f"├─ COST")
    print(f"│  20 ↓ steps per query                 {A['steps']/n:6.2f}")
    print(f"│  21 ↓ tokens per query                {A['tokens']/n:8.0f}")
    print(f"│  22 ↓ wall time per query             {A['wall']/n:6.1f} s")

    print(f"├─ RETRIEVAL USE")
    print(f"│  23 – retrieval rate, required        {p(A['kb_req_hit'], A['kb_req_n']):6.1f}%   "
          f"| not required {p(A['kb_not_hit'], A['kb_not_n']):.1f}%")

    print(f"├─ STABILITY")
    print(f"│  24 ↓ template spread, full coverage  {A['phrase_spread']:6.3f}")
    print(f"│        template spread, recall         {A['phrase_spread_rec']:6.3f}")
    print(f"│        template spread, metric 13      {A['phrase_spread_leak']:6.3f}")
    print(f"╰─       template spread, metric 14      {A['phrase_spread_leak_v']:6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run dirs, results.jsonl paths, or shard globs")
    ap.add_argument("--cap", type=int, default=20, help="max_tool_steps used for the run")
    ap.add_argument("--by", choices=["category", "branch", "scenario"], default=None)
    a = ap.parse_args()

    for run in a.runs:
        items, rows = load([run])
        if not rows:
            print(f"\n!! no rows matched {run}", file=sys.stderr)
            continue
        name = Path(run.rstrip("/*")).name
        report(name, score(items, rows, a.cap))
        if a.by:
            groups = defaultdict(dict)
            for iid, r in rows.items():
                it = items.get(iid)
                if it:
                    groups[it[a.by] if a.by != "branch" else (it.get("branch") or "-")][iid] = r
            for g in sorted(groups):
                report(f"{name} · {a.by}={g}", score(items, groups[g], a.cap))


if __name__ == "__main__":
    main()
