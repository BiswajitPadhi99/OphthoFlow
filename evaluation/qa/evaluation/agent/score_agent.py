#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DROPPED, accuracy, bin_stats, cell_macro_f1, cell_of, ci,
                    cluster_boot, core, load, macro_f1_agg, majority, multi_prf,
                    n_scales, numeric_stats, off_by_one, pct, qwk, shorts)

PRICE_IN, PRICE_CACHED, PRICE_OUT = 1.75, 0.18, 14.00


def cost_usd(g):
    fresh = sum(r["prompt_tokens"] - r["cached_tokens"] for r in g)
    cached = sum(r["cached_tokens"] for r in g)
    out = sum(r["completion_tokens"] for r in g)
    return (fresh * PRICE_IN + cached * PRICE_CACHED + out * PRICE_OUT) / 1e6


def hdr(title):
    print(f"\n\n{title}")
    print("=" * len(title))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=None)
    ap.add_argument("--boot", type=int, default=400)
    args = ap.parse_args()

    allrecs, dropped, n_raw = load(args.run_dir)
    recs = core(allrecs)
    sh = shorts(allrecs)
    B = args.boot

    print("AGENT ARM — gpt-5.3 · run v1_gpt53_full")
    print("=" * 96)
    print(f"  results rows {n_raw:,} unique items")
    for (ct, st), n in sorted(dropped.items()):
        print(f"  DROPPED  {ct}/{st:<6} {n:>6,}   {DROPPED[(ct, st)]}")
    print(f"  EXCLUDED from headline: Short {len(sh):,} items — reported separately, never mixed")
    print("           into a headline percentage.")
    print(f"  HEADLINE {len(recs):,} items (Bin / MCQ / Ord / Multi)")
    print("\n  Strict regex/string matching only — the LLM-as-normalizer is NOT run.")

    hdr("1. PARSE DIAGNOSTICS — where answers land before any scoring")
    print("  no-answer  = no 'ANSWER:' line recovered from the reply")
    print("  off-space  = an answer was given but is not in the item's own answer space")
    print("               (Bin validates against {Yes,No}; MCQ/Ord/Multi against the options;")
    print("                numeric Short against 'contains a number'; categorical Short against")
    print("                label_space — this last one is the normalizer's job and is unrun)")
    print("  All three count as INCORRECT wherever they are scored, never as exclusions.")
    print("  THIS TABLE COVERS ALL STYLES INCLUDING SHORT.\n")
    print(f"  {'content type':22}{'style':10}{'n':>7}{'in-space':>10}{'off-space':>11}"
          f"{'no-answer':>11}{'error':>7}{'unparseable':>13}")
    print("  " + "-" * 91)
    byc = collections.defaultdict(list)
    for r in allrecs:
        byc[cell_of(r)].append(r)
    for k in sorted(byc):
        g = byc[k]
        c = collections.Counter(r["status"] for r in g)
        unp = c["off_space"] + c["no_answer"] + c["error"]
        mark = "  <-- excluded from headline" if g[0]["style"] == "Short" else ""
        print(f"  {k[0]:22}{k[1]:10}{len(g):>7,}{c['ok']:>10,}{c['off_space']:>11,}"
              f"{c['no_answer']:>11,}{c['error']:>7,}{unp/len(g)*100:>12.1f}%{mark}")
    for label, g in (("HEADLINE (no Short)", recs), ("Short", sh), ("ALL", allrecs)):
        c = collections.Counter(r["status"] for r in g)
        unp = c["off_space"] + c["no_answer"] + c["error"]
        if label == "HEADLINE (no Short)":
            print("  " + "-" * 91)
        print(f"  {label:22}{'':10}{len(g):>7,}{c['ok']:>10,}{c['off_space']:>11,}"
              f"{c['no_answer']:>11,}{c['error']:>7,}{unp/len(g)*100:>12.1f}%")
    resc = sum(1 for r in sh if r["status"] == "off_space" and not r["numeric"])
    print(f"\n  {resc:,} off-space answers are categorical Short — the items the LLM-as-normalizer")
    print("  targets. Strict matching scores every one of them WRONG.")

    hdr("2. BY CONTENT TYPE — headline, closed-ended styles only (no Short)")
    print("  acc = strict accuracy over all headline items incl. unparseable. maj = best constant")
    print("  predictor on the slice. lift = acc - maj, and it is the load-bearing column.\n")
    print("  macro-F1 is the unweighted mean of the row's per-cell macro-F1 — labels are NOT")
    print("  pooled across cells, which would average over a label space no question has.\n")
    print(f"  {'content type':22}{'n':>7}{'acc':>8}{'95% CI':>14}{'maj':>8}{'lift':>9}"
          f"{'macro-F1':>11}{'95% CI':>14}{'unp':>7}")
    print("  " + "-" * 96)
    bct = collections.defaultdict(list)
    for r in recs:
        bct[r["content_type"]].append(r)
    for ct in sorted(bct) + ["OVERALL"]:
        g = bct[ct] if ct != "OVERALL" else recs
        if ct == "OVERALL":
            print("  " + "-" * 96)
        a, m = accuracy(g), majority(g)
        lo, hi = cluster_boot(g, accuracy, B)
        f1 = macro_f1_agg(g)
        flo, fhi = cluster_boot(g, macro_f1_agg, B)
        u = sum(1 for r in g if r["unparseable"]) / len(g)
        print(f"  {ct:22}{len(g):>7,}{pct(a)}{ci(lo,hi):>14}{pct(m)}"
              f"{(a-m)*100:>+8.1f}pp{pct(f1,10)}{ci(flo,fhi):>14}{u*100:>6.1f}%")

    hdr("3. BY CONTENT TYPE x STYLE — the right metric per cell")
    print("  Bin adds sensitivity/specificity/MCC · Ord adds QWK and off-by-one ·")
    print("  Multi is led by micro-F1 (exact-set equality turns any over-prediction into a total")
    print("  miss) · numeric Short is led by MAE/within-tolerance, not accuracy.\n")
    print("  Ordinal cells can span several scales (severity/Ord mixes 12-stage AMD, 5-stage DR")
    print("  and 4-stage OCT-AMD); QWK and off-by-1 are computed per scale and pooled by n.\n")
    print(f"  {'content type':22}{'style':10}{'n':>6}{'acc':>8}{'95% CI':>14}{'maj':>8}"
          f"{'lift':>9}{'macro-F1':>10}   extra")
    print("  " + "-" * 112)
    bcell = collections.defaultdict(list)
    for r in recs:
        bcell[cell_of(r)].append(r)
    for k in sorted(bcell):
        g = bcell[k]
        ct, st = k
        a, m = accuracy(g), majority(g)
        lo, hi = cluster_boot(g, accuracy, B)
        extra = ""
        if st == "Bin":
            b = bin_stats(g)
            extra = (f"sens {pct(b['sens'],4)} spec {pct(b['spec'],4)} "
                     f"MCC {b['mcc']:+.3f}" if b["mcc"] is not None else "")
            extra += f"  (pos {b['npos']:,}/neg {b['nneg']:,})"
        elif st == "Ord":
            q, o, ns = qwk(g), off_by_one(g), n_scales(g)
            extra = (f"QWK {q:+.3f}  off-by-1 {pct(o,5)}"
                     f"{'  ('+str(ns)+' scales)' if ns > 1 else ''}" if q is not None else "")
        elif st == "Multi":
            p = multi_prf(g)
            extra = (f"micro-F1 {p['micro_f1']*100:5.1f}%  P {p['micro_p']*100:4.1f}% "
                     f"R {p['micro_r']*100:4.1f}%  Jaccard {p['jaccard']*100:4.1f}%  "
                     f"{p['n_labels']} labels")
        elif st == "Short-num":
            s = numeric_stats(g)
            if s:
                extra = (f"MAE {s['mae']:.3f}  RMSE {s['rmse']:.3f}  R2 {s['r2']:+.3f}  "
                         f"within±{s['tol']} {pct(s['within'],5)}  a number was given in "
                         f"{pct(s['coverage'],5)}")
        elif st == "Short-cat":
            extra = "strict match only; targeted by the normalizer"
        print(f"  {ct:22}{st:10}{len(g):>6,}{pct(a)}{ci(lo,hi):>14}{pct(m)}{(a-m)*100:>+8.1f}pp"
              f"{pct(cell_macro_f1(g),9)}   {extra}")

    hdr("4. BY CONTENT TYPE x ID/OOD")
    print("  OOD exists for 5 of 10 content types only: diagnosis_binary, severity,")
    print("  modality_id, demographic, quality.\n")
    print(f"  {'content type':22}{'split':6}{'n':>7}{'acc':>8}{'95% CI':>14}{'maj':>8}{'lift':>9}"
          f"{'macro-F1':>10}{'unp':>7}   ID-OOD")
    print("  " + "-" * 100)
    for ct in sorted(bct):
        per = {}
        for sp in ("ID", "OOD"):
            g = [r for r in bct[ct] if r["split"] == sp]
            if not g:
                continue
            per[sp] = accuracy(g)
            lo, hi = cluster_boot(g, accuracy, B)
            a, m = accuracy(g), majority(g)
            u = sum(1 for r in g if r["unparseable"]) / len(g)
            gap = ""
            if sp == "OOD" and "ID" in per:
                gap = f"{(per['ID']-per['OOD'])*100:+.1f}pp"
            print(f"  {ct:22}{sp:6}{len(g):>7,}{pct(a)}{ci(lo,hi):>14}{pct(m)}"
                  f"{(a-m)*100:>+8.1f}pp{pct(macro_f1_agg(g),9)}{u*100:>6.1f}%   {gap}")
    for sp in ("ID", "OOD"):
        g = [r for r in recs if r["split"] == sp]
        a, m = accuracy(g), majority(g)
        lo, hi = cluster_boot(g, accuracy, B)
        print(f"  {'ALL':22}{sp:6}{len(g):>7,}{pct(a)}{ci(lo,hi):>14}{pct(m)}"
              f"{(a-m)*100:>+8.1f}pp{pct(macro_f1_agg(g),9)}")

    hdr("5. BY STYLE")
    print(f"  {'style':10}{'n':>7}{'acc':>8}{'95% CI':>14}{'maj':>8}{'lift':>9}{'macro-F1':>10}"
          f"{'unp':>7}")
    print("  " + "-" * 74)
    for st in ("Bin", "MCQ", "Ord", "Multi", "Short"):
        g = [r for r in recs if r["style"] == st]
        if not g:
            continue
        a, m = accuracy(g), majority(g)
        lo, hi = cluster_boot(g, accuracy, B)
        u = sum(1 for r in g if r["unparseable"]) / len(g)
        print(f"  {st:10}{len(g):>7,}{pct(a)}{ci(lo,hi):>14}{pct(m)}{(a-m)*100:>+8.1f}pp"
              f"{pct(macro_f1_agg(g),9)}{u*100:>6.1f}%")

    hdr("6. COST AND LATENCY")
    print("  gpt-5.3 at $1.75 / $0.18 cached / $14.00 per 1M tokens.")
    print("  $/correct divides the slice's cost by its strictly-correct answers — an unparseable")
    print("  answer is paid for and returns nothing, which is the point of the column.\n")
    print(f"  {'content type':22}{'n':>7}{'tok/Q':>9}{'cached':>8}{'LLM':>6}{'tool':>6}{'RAG':>6}"
          f"{'s/Q':>7}{'$ total':>10}{'$/Q':>8}{'$/correct':>11}")
    print("  " + "-" * 100)
    for ct in sorted(bct) + ["OVERALL"]:
        g = bct[ct] if ct != "OVERALL" else recs
        n = len(g)
        tok = sum(r["total_tokens"] for r in g) / n
        cached = sum(r["cached_tokens"] for r in g) / max(sum(r["prompt_tokens"] for r in g), 1)
        c = cost_usd(g)
        nh = sum(1 for r in g if r["hit"])
        print(f"  {ct:22}{n:>7,}{tok:>9,.0f}{cached*100:>7.0f}%"
              f"{sum(r['n_llm_calls'] for r in g)/n:>6.1f}"
              f"{sum(r['n_tool_calls'] for r in g)/n:>6.1f}"
              f"{sum(r['n_rag_calls'] for r in g)/n:>6.2f}"
              f"{sum(r['wall_s'] for r in g)/n:>7.1f}{c:>10,.2f}{c/n:>8.4f}"
              f"{(c/nh if nh else float('nan')):>11.4f}")
    print(f"\n  headline set only. throttles {sum(r['throttles'] for r in recs):,} · "
          f"total tokens {sum(r['total_tokens'] for r in recs):,} · "
          f"wall {sum(r['wall_s'] for r in recs)/3600:,.1f} agent-hours")
    print(f"  WHOLE RUN incl. Short and dropped items: {n_raw:,} items · "
          f"${cost_usd(allrecs) + 0:,.2f} over the {len(allrecs):,} scored + "
          f"{sum(dropped.values()):,} dropped · "
          f"{sum(r['total_tokens'] for r in allrecs):,} tokens")
    print("  Short answers were paid for whether or not they can be scored — excluding them from")
    print("  the accuracy tables does not refund the spend.")

    hdr("7. SHORT ANSWERS — reported separately, NOT in any headline number")
    print("  Two different things live here and they must not be averaged together:")
    print("    Short-num  gold is a bare number (cup-disc ratio, age). Scored on tolerance.")
    print("    Short-cat  gold is a category. Strict matching only.\n")
    print(f"  {'content type':22}{'style':10}{'n':>7}{'acc':>8}{'maj':>8}{'lift':>9}"
          f"{'off-space':>11}   note")
    print("  " + "-" * 104)
    bsh = collections.defaultdict(list)
    for r in sh:
        bsh[cell_of(r)].append(r)
    for k in sorted(bsh, key=lambda x: (x[1], x[0])):
        g = bsh[k]
        a, m = accuracy(g), majority(g)
        off = sum(1 for r in g if r["status"] == "off_space") / len(g)
        if k[1] == "Short-num":
            s = numeric_stats(g)
            note = (f"MAE {s['mae']:.3f} RMSE {s['rmse']:.3f} R2 {s['r2']:+.3f} "
                    f"within±{s['tol']}; a number was given in {pct(s['coverage'],4)}") if s else ""
        else:
            note = "needs the normalizer"
        print(f"  {k[0]:22}{k[1]:10}{len(g):>7,}{pct(a)}{pct(m)}{(a-m)*100:>+8.1f}pp"
              f"{off*100:>10.1f}%   {note}")
    for label, g in (("ALL Short-num", [r for r in sh if r["numeric"]]),
                     ("ALL Short-cat", [r for r in sh if not r["numeric"]])):
        a, m = accuracy(g), majority(g)
        off = sum(1 for r in g if r["status"] == "off_space") / len(g)
        print(f"  {label:22}{'':10}{len(g):>7,}{pct(a)}{pct(m)}{(a-m)*100:>+8.1f}pp"
              f"{off*100:>10.1f}%")


if __name__ == "__main__":
    main()
