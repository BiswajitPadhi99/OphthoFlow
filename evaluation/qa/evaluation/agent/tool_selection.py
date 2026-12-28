#!/usr/bin/env python3
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import accuracy, ci, cluster_boot, core, load, majority, pct

OMAP = json.load(open(HERE.parent / "oracle" / "oracle_map.json"))
SUMMARY = HERE / "trace_summary.jsonl"
AUTO_ROUTED = {"modality_id", "quality"}


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else None
    allrecs, dropped, _ = load(run)
    recs = core(allrecs)
    tr = {}
    for line in SUMMARY.open():
        d = json.loads(line)
        tr[d.pop("item_id")] = d

    for r in recs:
        cell = f"{r['dataset']}::{r['content_type']}::{r['style']}"
        r["oracle_tool"] = (OMAP.get(cell) or {}).get("tool")
        t = tr.get(r["item_id"], {})
        r["tools"] = t.get("tools_called") or []
        r["failed"] = t.get("tools_failed") or []
        r["n_rag"] = t.get("n_rag") or 0
        r["grounded"] = t.get("grounded")
        r["hit_tool"] = r["oracle_tool"] in r["tools"]
        r["first_ok"] = bool(r["tools"]) and r["tools"][0] == r["oracle_tool"]
        r["auto"] = r["content_type"] in AUTO_ROUTED

    print("TOOL SELECTION — agent arm gpt-5.3")
    print("=" * 100)
    n_map = sum(1 for r in recs if r["oracle_tool"])
    print(f"  {len(recs):,} headline items (Bin/MCQ/Ord/Multi; Short excluded) · oracle tool "
          f"resolved for {n_map:,} ({n_map/len(recs)*100:.1f}%)")
    auto = [r for r in recs if r["auto"]]
    print(f"  {len(auto):,} items are AUTO-ROUTED (modality_id, quality): the router runs the "
          "correct tool")
    print("  before the agent plans, so they are excluded from the routing rates below.\n")

    routed = [r for r in recs if r["oracle_tool"] and not r["auto"]]

    print(f"  {'content type':22}{'n':>7}{'oracle tool':>13}{'95% CI':>14}{'first call':>12}"
          f"{'calls/Q':>9}{'wasted':>9}{'failed':>9}{'RAG':>8}")
    print(f"  {'':22}{'':7}{'called':>13}{'':14}{'correct':>12}")
    print("  " + "-" * 100)

    def block(label, g):
        if not g:
            return
        lo, hi = cluster_boot(g, lambda h: sum(1 for r in h if r["hit_tool"]) / len(h), 200)
        calls = sum(len(r["tools"]) for r in g) / len(g)
        right = sum(sum(1 for t in r["tools"] if t == r["oracle_tool"]) for r in g)
        tot = sum(len(r["tools"]) for r in g)
        print(f"  {label:22}{len(g):>7,}"
              f"{sum(1 for r in g if r['hit_tool'])/len(g)*100:>12.1f}%{ci(lo,hi):>14}"
              f"{sum(1 for r in g if r['first_ok'])/len(g)*100:>11.1f}%"
              f"{calls:>9.1f}{(1-right/max(tot,1))*100:>8.0f}%"
              f"{sum(len(r['failed']) for r in g)/max(tot,1)*100:>8.1f}%"
              f"{sum(1 for r in g if r['n_rag'])/len(g)*100:>7.0f}%")

    byct = collections.defaultdict(list)
    for r in routed:
        byct[r["content_type"]].append(r)
    for ct in sorted(byct):
        block(ct, byct[ct])
    print("  " + "-" * 100)
    block("ALL (routed)", routed)
    print("\n  wasted = share of all tool calls that were not the oracle tool for that item.")
    print("  failed = share of calls whose tool returned an error.")

    print("\n\nDOES ROUTING EXPLAIN THE ANSWER? — accuracy conditioned on reaching the right tool")
    print("=" * 100)
    print(f"  {'content type':22}{'oracle tool called':>32}{'oracle tool NOT called':>34}"
          f"{'delta':>9}")
    print(f"  {'':22}{'n':>10}{'acc':>9}{'maj':>9}{'n':>12}{'acc':>9}{'maj':>9}")
    print("  " + "-" * 100)
    for ct in sorted(byct) + ["ALL (routed)"]:
        g = byct[ct] if ct != "ALL (routed)" else routed
        a = [r for r in g if r["hit_tool"]]
        b = [r for r in g if not r["hit_tool"]]
        if not a or not b:
            aa = accuracy(a) if a else None
            print(f"  {ct:22}{len(a):>10,}{pct(aa,8)}{pct(majority(a) if a else None,8)}"
                  f"{len(b):>12,}{'—':>9}{'—':>9}{'—':>9}")
            continue
        if ct == "ALL (routed)":
            print("  " + "-" * 100)
        print(f"  {ct:22}{len(a):>10,}{pct(accuracy(a),8)}{pct(majority(a),8)}"
              f"{len(b):>12,}{pct(accuracy(b),8)}{pct(majority(b),8)}"
              f"{(accuracy(a)-accuracy(b))*100:>+8.1f}pp")

    print("\n\nWHAT IT REACHED FOR INSTEAD — top substitutions when the oracle tool was missed")
    print("=" * 100)
    sub = collections.Counter()
    for r in routed:
        if r["hit_tool"]:
            continue
        for t in r["tools"]:
            sub[(r["content_type"], r["oracle_tool"], t)] += 1
    print(f"  {'content type':22}{'should have called':42}{'called instead':42}{'n':>6}")
    print("  " + "-" * 112)
    for (ct, want, got), n in sub.most_common(18):
        print(f"  {ct:22}{want:42}{got:42}{n:>6,}")

    print("\n\nTOOL FAILURES AND RAG")
    print("=" * 100)
    fails = collections.Counter(t for r in recs for t in r["failed"])
    tot_calls = sum(len(r["tools"]) for r in recs)
    tot_fail = sum(len(r["failed"]) for r in recs)
    print(f"  {tot_fail:,} failed tool calls of {tot_calls:,} ({tot_fail/max(tot_calls,1)*100:.1f}%)"
          f" · {sum(1 for r in recs if r['failed']):,} items hit at least one failure")
    for t, n in fails.most_common(10):
        print(f"    {t:46}{n:>6,}")
    print(f"\n  {'content type':22}{'items w/ a failed call':>24}{'acc':>9}"
          f"{'items w/o':>12}{'acc':>9}{'delta':>10}")
    print("  " + "-" * 88)
    for ct in sorted(byct):
        g = byct[ct]
        f = [r for r in g if r["failed"]]
        o = [r for r in g if not r["failed"]]
        if not f or not o:
            continue
        print(f"  {ct:22}{len(f):>24,}{pct(accuracy(f),8)}{len(o):>12,}{pct(accuracy(o),8)}"
              f"{(accuracy(f)-accuracy(o))*100:>+9.1f}pp")

    rag = [r for r in recs if r["n_rag"]]
    if rag:
        print(f"\n  RAG used on {len(rag):,} of {len(recs):,} items ({len(rag)/len(recs)*100:.1f}%)"
              f" · acc with RAG {pct(accuracy(rag),5)} vs without "
              f"{pct(accuracy([r for r in recs if not r['n_rag']]),5)}")
    gr = [r for r in recs if r["grounded"] is not None]
    if gr:
        ok = [r for r in gr if r["grounded"]]
        print(f"\n  self-reported grounded on {len(ok):,} of {len(gr):,} items that ran a "
              f"refine check ({len(ok)/len(gr)*100:.1f}%)")
        if ok and len(ok) < len(gr):
            print(f"  acc when self-reported grounded {pct(accuracy(ok),5)} vs not "
                  f"{pct(accuracy([r for r in gr if not r['grounded']]),5)}")


if __name__ == "__main__":
    main()
