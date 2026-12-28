#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import metric_lib as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports"
OUT.mkdir(exist_ok=True)
EVAL = HERE.parent
CI_FLOOR = 30

CT_ORDER = ["modality_id", "quality", "diagnosis_binary", "diagnosis_multiclass", "severity",
            "progression", "systemic", "demographic", "anat_quant_cupdisc", "anat_quant_lesion"]
DIS_ORDER = ["MI", "COPD", "stroke", "dementia", "parkinsonism", "ESRD"]


def stats(g):
    if not g:
        return None
    d = M.headline(g)
    d["suppressed"] = len(g) < CI_FLOOR
    if d["suppressed"]:
        ok = [r for r in g if r["status"] != "error"]
        d["k_of_n"] = f"{sum(1 for r in ok if r['hit'])}/{len(ok)}"
    return d


def by(recs, keyfn, order=None):
    g = M.group(recs, keyfn)
    keys = order or sorted(g, key=lambda k: -len(g[k]))
    return {str(k): stats(g[k]) for k in keys if k in g}


def style_specific(recs):
    out = {}
    g = M.group(recs, lambda r: r["style"])
    if "Bin" in g:
        ok = [r for r in g["Bin"] if r["status"] != "error"]
        out["Bin"] = dict(n=len(g["Bin"]), **{k: v for k, v in M.bin_stats(ok).items()})
    for st in ("MCQ", "Ord"):
        if st in g:
            ok = [r for r in g[st] if r["status"] != "error"]
            out[st] = dict(n=len(g[st]), macro_f1=M.macro_f1_of(g[st]))
            if st == "Ord":
                out[st].update(qwk=M.qwk(ok), off_by_one=M.off_by_one(ok))
    if "Multi" in g:
        ok = [r for r in g["Multi"] if r["status"] != "error"]
        p = M.multi_prf(ok)
        empty = sum(1 for r in ok if not M.to_set(r["gold"])) / len(ok) if ok else None
        out["Multi"] = dict(n=len(g["Multi"]), exact_set=M.accuracy(g["Multi"]),
                            always_empty_floor=empty, **p)
    sh = g.get("Short", [])
    cat = [r for r in sh if not r["numeric"]]
    num = [r for r in sh if r["numeric"]]
    if cat:
        out["Short-cat"] = stats(cat)
    if num:
        ok = [r for r in num if r["status"] != "error"]
        ns = M.numeric_stats(ok) if ok else None
        out["Short-num"] = dict(n=len(num), **(ns or {}))
    return out


def failure_block(recs, arm_name, short_mode):
    closed = [r for r in recs if r["style"] in M.CLOSED and r["status"] != "error"]
    out = {"closed_ended": {
        "n": len(closed),
        "unparseable": sum(1 for r in closed if r["unparseable"]) / len(closed) if closed else None,
        "by_style": {st: (sum(1 for r in v if r["unparseable"]) / len(v))
                     for st, v in M.group(closed, lambda r: r["style"]).items()},
        "by_content_type": {ct: (sum(1 for r in v if r["unparseable"]) / len(v))
                            for ct, v in M.group(closed, lambda r: r["content_type"]).items()},
    }}
    nf = EVAL / "normalizer" / "output" / f"normalized_short_{arm_name}.json"
    if short_mode != "normalized" or not nf.exists():
        out["short"] = {"available": False,
                        "why": "no normalizer pass for this arm"}
        return out
    items = json.loads(nf.read_text())["items"]
    keep = {r["item_id"] for r in recs if r["style"] == "Short"}
    sub = {k: v for k, v in items.items() if k in keep}
    n = len(sub)
    post = collections.Counter()
    for v in sub.values():
        f = v.get("final")
        if f is None:
            post["no_answer"] += 1
        elif str(f).upper() == "DECLINED":
            post["DECLINED"] += 1
        elif str(f).upper() == "NONE":
            post["NONE"] += 1
    strict_ok = sum(1 for v in sub.values() if v.get("strict") is not None)
    out["short"] = {
        "available": True, "n": n,
        "pre_normalizer": {"strict_resolved": strict_ok, "unparsed": n - strict_ok,
                           "rate": (n - strict_ok) / n if n else None},
        "post_normalizer": {**{k: post.get(k, 0) for k in ("no_answer", "DECLINED", "NONE")},
                            "total_unresolved": sum(post.values()),
                            "rate": sum(post.values()) / n if n else None},
    }
    return out


def tool_block(recs, run_dir):
    tdir = Path(run_dir) / "traces"
    if not tdir.is_dir():
        return None
    omap = json.loads((EVAL / "oracle" / "oracle_map.json").read_text())
    want = {k: v.get("tool") for k, v in omap.items()}
    AUTO = {"modality_id", "quality"}
    calls = {}
    for ct in os.scandir(tdir):
        if not ct.is_dir():
            continue
        for itd in os.scandir(ct.path):
            if not itd.is_dir():
                continue
            p = os.path.join(itd.path, "trace.jsonl")
            if not os.path.exists(p):
                continue
            sel, ran = [], 0
            for line in open(p):
                if '"action"' not in line and '"tool_result"' not in line:
                    continue
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                ty = e.get("type")
                if ty == "action":
                    a = e.get("action")
                    if isinstance(a, str):
                        a = [a]
                    for t in (a or []):
                        if t and t != "search_knowledge_base":
                            sel.append(t)
                elif ty == "tool_result":
                    t = e.get("tool")
                    if t and t != "search_knowledge_base":
                        sel.append(t)
                        ran += 1
            calls[itd.name] = (sel, ran)
    scored = auto = hit = 0
    counts = []
    per_ct = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        entry = calls.get(r["item_id"])
        if entry is None:
            continue
        got, ran = entry
        counts.append(ran)
        if r["content_type"] in AUTO:
            auto += 1
            continue
        exp = want.get(f"{r['dataset']}::{r['content_type']}::{r['style']}")
        if not exp:
            continue
        scored += 1
        ok = exp in got
        hit += ok
        per_ct[r["content_type"]][0] += ok
        per_ct[r["content_type"]][1] += 1
    counts.sort()
    def med(x):
        return (x[len(x) // 2] if len(x) % 2 else (x[len(x) // 2 - 1] + x[len(x) // 2]) / 2) if x else None
    return {
        "routing": {"n_scored": scored, "n_auto_routed": auto,
                    "accuracy": hit / scored if scored else None,
                    "by_content_type": {k: {"n": v[1], "accuracy": v[0] / v[1] if v[1] else None}
                                        for k, v in sorted(per_ct.items())}},
        "tool_calls": {"n_items": len(counts),
                       "mean": sum(counts) / len(counts) if counts else None,
                       "min": counts[0] if counts else None,
                       "max": counts[-1] if counts else None, "median": med(counts)},
    }


def template_variance(recs):
    out = {}
    for ct, g in M.group(recs, lambda r: r["content_type"]).items():
        accs = [M.accuracy(v) for v in M.group(g, lambda r: r["template_id"]).values()
                if len(v) >= CI_FLOOR]
        accs = [a for a in accs if a is not None]
        if len(accs) < 2:
            continue
        m = sum(accs) / len(accs)
        out[ct] = {"n_templates": len(accs), "min": min(accs), "max": max(accs), "mean": m,
                   "spread": max(accs) - min(accs),
                   "std": (sum((a - m) ** 2 for a in accs) / len(accs)) ** 0.5}
    return out


def cost_block(recs):
    n = len(recs)
    hits = sum(1 for r in recs if r["hit"])
    tot = sum(r["total_tokens"] for r in recs)
    return {"n": n, "total_tokens": tot, "tokens_per_item": tot / n if n else None,
            "tokens_per_correct": tot / hits if hits else None,
            "mean_tool_calls": sum(r["n_tool_calls"] for r in recs) / n if n else None,
            "mean_llm_calls": sum(r["n_llm_calls"] for r in recs) / n if n else None,
            "mean_rag_calls": sum(r["n_rag_calls"] for r in recs) / n if n else None,
            "mean_wall_s": sum(r["wall_s"] for r in recs) / n if n else None}


def score_base(arm, base, with_tools):
    recs, n_rows = M.load_arm(EVAL / arm["run"], base, arm["short_mode"])
    if not recs:
        return None
    close_only = [r for r in recs if r["style"] != "Short"]
    out = {
        "n_items": len(recs), "n_rows_in_run": n_rows,
        "headline": {"close_only": stats(close_only), "all": stats(recs)},
        "by_style": by(recs, lambda r: r["style"]),
        "by_content_type": by(recs, lambda r: r["content_type"], CT_ORDER),
        "by_split": by(recs, lambda r: r["split"], ["ID", "OOD"]),
        "by_modality": by(recs, lambda r: r["modality"], ["CFP", "OCT", "SLO", "RNFLT"]),
        "ct_x_style": by(recs, lambda r: f"{r['content_type']}|{r['style']}"),
        "ct_x_split": by(recs, lambda r: f"{r['content_type']}|{r['split']}"),
        "ct_x_modality": by(recs, lambda r: f"{r['content_type']}|{r['modality']}"),
        "style_x_split": by(recs, lambda r: f"{r['style']}|{r['split']}"),
        "ct_x_style_x_split": by(recs, lambda r: f"{r['content_type']}|{r['style']}|{r['split']}"),
        "by_dataset": by(recs, lambda r: r["dataset"]),
        "by_cell": by(recs, lambda r: f"{r['dataset']}::{r['content_type']}::{r['style']}"),
        "template_variance": template_variance(recs),
        "style_specific": style_specific(recs),
        "failure": failure_block(recs, arm["name"], arm["short_mode"]),
        "cost": cost_block(recs),
    }
    sy = [r for r in recs if r["disease"]]
    if sy:
        out["systemic_disease"] = {
            "by_disease": by(sy, lambda r: r["disease"], DIS_ORDER),
            "disease_x_style": by(sy, lambda r: f"{r['disease']}|{r['style']}"),
        }
    if with_tools and arm["group"] in ("agent", "react"):
        out["tools"] = tool_block(recs, EVAL / arm["run"])
    return out


def row(name, d, w=32):
    if d is None:
        return None
    if d.get("suppressed"):
        return f"| {name[:w]:{w}} | {d['n']:>6,} | {d['k_of_n']:>14} | *n<{CI_FLOOR}* | | | |"
    return (f"| {name[:w]:{w}} | {d['n']:>6,} | {M.pct(d['macro_f1'])} | {M.pct(d['accuracy'])} "
            f"| {M.pct(d['balanced_accuracy'])} | {M.pct(d['majority'])} | {M.pct(d['chance'])} |")


def num(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


HDR = ("| slice | n | macro-F1 | acc | bal-acc | majority | chance |\n"
       "|---|--:|--:|--:|--:|--:|--:|")


def table(title, d, note=None):
    lines = [f"### {title}", ""]
    if note:
        lines += [note, ""]
    lines.append(HDR)
    for k, v in d.items():
        r = row(k, v)
        if r:
            lines.append(r)
    lines.append("")
    return lines


def render(arm, res):
    disp = M.display_name(arm["name"])
    L = [f"# {disp} — evaluation report", ""]
    L += [f"Group **{arm['group']}** · run `{arm['run']}` · Short mode **{arm['short_mode']}**"
          + (f" · run id `{arm['name']}`" if disp != arm["name"] else ""), ""]
    if arm.get("note"):
        L += [f"> **{arm['note']}**", ""]
    L += ["Unparseable answers count as WRONG and stay in the",
          "denominator; runtime errors are excluded and counted separately.", ""]

    for base, r in res.items():
        if r is None:
            continue
        L += [f"---", "", f"## Base: {base} ({r['n_items']:,} items)", ""]
        L += ["### Headline", "", HDR]
        L.append(row("acc (close only)", r["headline"]["close_only"]))
        L.append(row("acc (all)", r["headline"]["all"]))
        L.append("")
        h = r["headline"]["all"]
        L += [f"Errors excluded: **{h['n_error']:,}** · unparseable (scored wrong): "
              f"**{M.pct(h['unparseable']).strip()}** · lift over majority: "
              f"**{M.pct(h['lift']).strip()}**", ""]

        L += table("By style", r["by_style"])
        L += table("By content type", r["by_content_type"])
        L += table("By split", r["by_split"])
        L += table("By modality", r["by_modality"])
        L += table("content_type × style", r["ct_x_style"])
        L += table("content_type × split", r["ct_x_split"],
                   "Only 5 content types have OOD items.")
        L += table("style × split", r["style_x_split"])
        L += table("content_type × modality", r["ct_x_modality"])
        L += table("content_type × style × split", r["ct_x_style_x_split"])

        if "systemic_disease" in r:
            L += table("Individual systemic disease", r["systemic_disease"]["by_disease"],
                       "Full base only — `systemic` is entirely UK Biobank.")
            L += table("Systemic disease × style", r["systemic_disease"]["disease_x_style"])

        ss = r["style_specific"]
        L += ["### Style-specific", ""]
        if "Bin" in ss:
            b = ss["Bin"]
            L += [f"- **Bin** (n={b['n']:,}) — sens {M.pct(b['sens']).strip()} · "
                  f"spec {M.pct(b['spec']).strip()} · MCC {num(b['mcc'])} · "
                  f"pos {b['npos']:,} / neg {b['nneg']:,}"]
        if "Ord" in ss:
            o = ss["Ord"]
            L += [f"- **Ord** (n={o['n']:,}) — QWK {num(o['qwk'])} · "
                  f"off-by-one {M.pct(o['off_by_one']).strip()} · "
                  f"macro-F1 {M.pct(o['macro_f1']).strip()}"]
        if "MCQ" in ss:
            L += [f"- **MCQ** (n={ss['MCQ']['n']:,}) — macro-F1 {M.pct(ss['MCQ']['macro_f1']).strip()}"]
        if "Multi" in ss:
            m = ss["Multi"]
            L += [f"- **Multi** (n={m['n']:,}) — exact-set {M.pct(m['exact_set']).strip()} vs "
                  f"always-empty floor {M.pct(m['always_empty_floor']).strip()} · "
                  f"micro-F1 {M.pct(m['micro_f1']).strip()} · per-label macro-F1 "
                  f"{M.pct(m['macro_f1']).strip()} · Jaccard {M.pct(m['jaccard']).strip()}"]
        if "Short-cat" in ss:
            L += [f"- **Short-categorical** (n={ss['Short-cat']['n']:,}) — "
                  f"macro-F1 {M.pct(ss['Short-cat']['macro_f1']).strip()} · "
                  f"acc {M.pct(ss['Short-cat']['accuracy']).strip()}"]
        if "Short-num" in ss and ss["Short-num"].get("mae") is not None:
            sn = ss["Short-num"]
            L += [f"- **Short-numeric** (n={sn['n']:,}) — MAE {num(sn['mae'])} · "
                  f"RMSE {num(sn['rmse'])} · R² {num(sn['r2'])} · "
                  f"within-tol {M.pct(sn['within']).strip()} · "
                  f"**coverage {M.pct(sn['coverage']).strip()}**"]
        L.append("")

        f = r["failure"]
        L += ["### Failure to answer", "",
              f"- **closed-ended unparseable**: {M.pct(f['closed_ended']['unparseable']).strip()} "
              f"of {f['closed_ended']['n']:,}"]
        if f["short"]["available"]:
            pre, post = f["short"]["pre_normalizer"], f["short"]["post_normalizer"]
            L += [f"- **Short, pre-normalizer unparsed**: {pre['unparsed']:,}/{f['short']['n']:,} "
                  f"({M.pct(pre['rate']).strip()})",
                  f"- **Short, post-normalizer unresolved**: {post['total_unresolved']:,} "
                  f"({M.pct(post['rate']).strip()}) — no_answer {post['no_answer']:,} · "
                  f"DECLINED {post['DECLINED']:,} · NONE {post['NONE']:,}"]
        else:
            L += [f"- **Short**: {f['short']['why']}"]
        L.append("")

        if r.get("tools"):
            t = r["tools"]
            L += ["### Tool use", "",
                  f"- **routing accuracy**: {M.pct(t['routing']['accuracy']).strip()} on "
                  f"{t['routing']['n_scored']:,} items "
                  f"({t['routing']['n_auto_routed']:,} auto-routed items excluded)",
                  f"- **tool calls per item**: mean {t['tool_calls']['mean']:.2f} · "
                  f"median {t['tool_calls']['median']} · min {t['tool_calls']['min']} · "
                  f"max {t['tool_calls']['max']}", ""]
            L += [HDR.split("\n")[0].replace("macro-F1 | acc | bal-acc | majority | chance",
                                             "routing acc | | | |"), HDR.split("\n")[1]]
            for k, v in t["routing"]["by_content_type"].items():
                L.append(f"| {k:32} | {v['n']:>6,} | {M.pct(v['accuracy'])} | | | | |")
            L.append("")

        c = r["cost"]
        L += ["### Cost", "",
              f"- tokens/item {c['tokens_per_item']:,.0f} · tokens/correct "
              f"{c['tokens_per_correct']:,.0f} · mean tool calls {c['mean_tool_calls']:.2f} · "
              f"mean wall {c['mean_wall_s']:.1f}s", ""]

        tv = r["template_variance"]
        if tv:
            L += ["### Template-phrasing spread (within content_type)", "",
                  "| content_type | templates | min | max | spread | std |", "|---|--:|--:|--:|--:|--:|"]
            for k, v in sorted(tv.items(), key=lambda x: -x[1]["spread"]):
                L.append(f"| {k} | {v['n_templates']} | {M.pct(v['min'])} | {M.pct(v['max'])} "
                         f"| {M.pct(v['spread'])} | {M.pct(v['std'])} |")
            L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--no-tools", action="store_true")
    a = ap.parse_args()
    arm = next((x for x in M.roster() if x["name"] == a.arm), None)
    if arm is None:
        raise SystemExit(f"unknown arm {a.arm!r}")
    res = {b: score_base(arm, b, not a.no_tools) for b in arm["bases"]}
    doc = {"arm": arm["name"], "group": arm["group"], "run": arm["run"],
           "short_mode": arm["short_mode"], "note": arm.get("note"), "bases": res}
    (OUT / f"{arm['name']}.json").write_text(json.dumps(doc, indent=2, default=str))
    (OUT / f"{arm['name']}.md").write_text(render(arm, res))
    for b, r in res.items():
        if r:
            h = r["headline"]["all"]
            print(f"  {arm['name']:24} {b:7} n={r['n_items']:>6,} "
                  f"acc={M.pct(h['accuracy']).strip()} mF1={M.pct(h['macro_f1']).strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
