#!/usr/bin/env python3
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
POOL = EVAL.parent
sys.path.insert(0, str(EVAL / "agent"))

from common import (as_num, bin_stats, cell_of, cluster_key, dataset_of,
                    is_numeric_gold, macro_f1, macro_f1_agg, majority, multi_prf, norm,
                    numeric_stats, off_by_one, qwk, to_set, tol_for)

ITEMS_FULL = POOL / "v1_selected" / "items.jsonl"
ITEMS_NONUKB = POOL / "v1_selected_nonukb" / "items.jsonl"
BASES = ("full", "nonukb")

SENTINELS = {"declined", "none"}

_WRAPPER = re.compile(r"<\|begin_of_box\|>|<\|end_of_box\|>|</?think>")


def clean_pred(p):
    if isinstance(p, str):
        return _WRAPPER.sub(" ", p).strip()
    return p

CLOSED = ("Bin", "MCQ", "Multi", "Ord")

_DIS_CANON = {
    "chronic obstructive pulmonary disease": "COPD", "copd": "COPD",
    "end-stage renal disease": "ESRD", "end stage renal disease": "ESRD", "esrd": "ESRD",
    "myocardial infarction": "MI", "mi": "MI",
    "dementia": "dementia", "parkinsonism": "parkinsonism", "stroke": "stroke",
}
_DIS_ORDER = ["MI", "COPD", "stroke", "dementia", "parkinsonism", "ESRD"]


def disease_of(it):
    if it.get("content_type") != "systemic":
        return None
    if it.get("style") == "MCQ":
        return _DIS_CANON.get(str(it.get("answer", "")).strip().lower())
    q = " " + str(it.get("question", "")).lower() + " "
    for phrase in ("chronic obstructive pulmonary disease", "end-stage renal disease",
                   "end stage renal disease", "myocardial infarction", "parkinsonism",
                   "dementia", "stroke"):
        if phrase in q:
            return _DIS_CANON[phrase]
    for abbr in ("copd", "esrd", "mi"):
        if re.search(rf"\b{abbr}\b", q):
            return _DIS_CANON[abbr]
    return None


def raw_pred(r):
    return r.get("parsed_answer") if "parsed_answer" in r else r.get("pred")


def is_error(r):
    if r.get("error"):
        return True
    return str(r.get("status") or "").lower() not in ("", "ok", "unmappable")


def score_item(it, r, short_mode="normalized"):
    style, gold = it["style"], it["answer"]
    if is_error(r):
        return "error", False, "<unparseable>"

    if style == "Short" and short_mode == "normalized":
        p = clean_pred(r.get("final_normalized_answer"))
        if p is None or not str(p).strip():
            return "no_answer", False, "<unparseable>"
        if str(p).strip().lower() in SENTINELS:
            return "off_space", False, "<unparseable>"
    else:
        p = clean_pred(raw_pred(r))
        if p is None or (not isinstance(p, (list, tuple, set)) and not str(p).strip()):
            return "no_answer", False, "<unparseable>"

    pn = norm(p)
    space = [norm(x) for x in (it.get("options") or it.get("label_space") or [])]

    if style == "Bin":
        if pn not in ("yes", "no"):
            return "off_space", False, "<unparseable>"
        return "ok", pn == norm(gold), pn
    if style in ("MCQ", "Ord"):
        if pn not in space:
            return "off_space", False, "<unparseable>"
        return "ok", pn == norm(gold), pn
    if style == "Multi":
        ps, gs = to_set(p), to_set(gold)
        if ps and not ps <= set(space):
            return "off_space", False, "<unparseable>"
        return "ok", ps == gs, ";".join(sorted(ps)) or "<empty>"
    if is_numeric_gold(gold):
        gv, pv = float(str(gold).strip()), as_num(p)
        if pv is None:
            return "off_space", False, "<unparseable>"
        return "ok", abs(pv - gv) <= tol_for(gv), str(pv)
    if pn not in space:
        return "off_space", False, "<unparseable>"
    return "ok", pn == norm(gold), pn


_ITEMS_CACHE = {}


def items_for(base):
    if base not in _ITEMS_CACHE:
        path = ITEMS_FULL if base == "full" else ITEMS_NONUKB
        _ITEMS_CACHE[base] = {json.loads(l)["item_id"]: json.loads(l) for l in path.open()}
    return _ITEMS_CACHE[base]


def load_arm(run_dir, base, short_mode="normalized"):
    run_dir = Path(run_dir)
    items = items_for(base)
    rows = {}
    for line in (run_dir / "results.jsonl").open():
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("item_id"):
            rows[d["item_id"]] = d
    recs = []
    for iid, it in items.items():
        r = rows.get(iid)
        if r is None:
            continue
        status, hit, pred = score_item(it, r, short_mode)
        recs.append(dict(
            item_id=iid, content_type=it["content_type"], style=it["style"], split=it["split"],
            dataset=dataset_of(iid, it["content_type"], it["style"]),
            template_id=it.get("template_id"), disease=disease_of(it),
            gold=it["answer"], gold_norm=norm(it["answer"]), pred=pred,
            options=it.get("options"), label_space=it.get("label_space"),
            status=status, hit=hit, unparseable=status in ("no_answer", "off_space", "error"),
            numeric=it["style"] == "Short" and is_numeric_gold(it["answer"]),
            image_id=it.get("image_id"), image_path=it.get("image_path"),
            dedup_unit=it.get("dedup_unit"), modality=it.get("modality_resolved"),
            total_tokens=r.get("total_tokens") or 0, n_llm_calls=r.get("n_llm_calls") or 0,
            n_tool_calls=r.get("n_tool_calls") or 0, n_rag_calls=r.get("n_rag_calls") or 0,
            wall_s=r.get("wall_s") or 0.0,
        ))
    return recs, len(rows)


def accuracy(g):
    ok = [r for r in g if r["status"] != "error"]
    return sum(1 for r in ok if r["hit"]) / len(ok) if ok else None


def _cell_bal_acc(g):
    by = collections.defaultdict(list)
    for r in g:
        by[r["gold_norm"]].append(r)
    if len(by) < 2:
        return None
    return sum(sum(1 for r in v if r["hit"]) / len(v) for v in by.values()) / len(by)


def balanced_accuracy(g):
    g = [r for r in g if r["status"] != "error" and r["style"] != "Multi" and not r["numeric"]]
    if not g:
        return None
    vals = [v for v in (_cell_bal_acc(c) for c in group(g, cell_of).values()) if v is not None]
    return sum(vals) / len(vals) if vals else None


def chance(g):
    g = [r for r in g if r["style"] != "Multi" and not r["numeric"]]
    if not g:
        return None
    vals = []
    for c in group(g, cell_of).values():
        ks = []
        for r in c:
            k = 2 if r["style"] == "Bin" else len(r.get("options") or r.get("label_space") or [])
            if k:
                ks.append(1.0 / k)
        if ks:
            vals.append(sum(ks) / len(ks))
    return sum(vals) / len(vals) if vals else None


def majority_of(g):
    ok = [r for r in g if r["status"] != "error"]
    return majority(ok) if ok else None


def macro_f1_of(g):
    ok = [r for r in g if r["status"] != "error"]
    return macro_f1_agg(ok) if ok else None


def headline(g):
    ok = [r for r in g if r["status"] != "error"]
    return dict(
        n=len(g), n_scored=len(ok), n_error=len(g) - len(ok),
        macro_f1=macro_f1_of(g), accuracy=accuracy(g), balanced_accuracy=balanced_accuracy(g),
        majority=majority_of(g), chance=chance(g),
        lift=(accuracy(g) - majority_of(g)) if accuracy(g) is not None
        and majority_of(g) is not None else None,
        unparseable=sum(1 for r in ok if r["unparseable"]) / len(ok) if ok else None,
    )


def group(recs, keyfn):
    out = collections.defaultdict(list)
    for r in recs:
        out[keyfn(r)].append(r)
    return out


def pct(v, w=6):
    return f"{v*100:>{w}.1f}%" if v is not None else f"{'—':>{w+1}}"


ROSTER = [
    dict(name="agent_glm-4.6v",        group="agent",  run="runs/agent_glm-4.6v"),
    dict(name="agent_gpt-4o-mini",     group="agent",  run="runs/agent_gpt-4o-mini"),
    dict(name="agent_gpt-5.3",         group="agent",  run="runs/agent_gpt-5.3"),
    dict(name="agent_qwen3.5-122b",    group="agent",  run="runs/agent_qwen3.5-122b"),
    dict(name="agent_gemma-4-31b",     group="agent",  run="runs/agent_gemma-4-31b",
         note="23 terminal errors of 25,000"),
    dict(name="react_internvl3.5-38b", group="react",  run="runs/react_internvl3.5-38b",
         note="20% subset — 4,999 items"),
    dict(name="react_llama-4-scout",   group="react",  run="runs/react_llama-4-scout"),
    dict(name="react_medgemma-27b",    group="react",  run="runs/react_medgemma-27b"),
    dict(name="vlm_glm-4.6v",          group="vlm",    run="vlm/runs/vlm_glm-4.6v"),
    dict(name="vlm_gpt-4o-mini",       group="vlm",    run="vlm/runs/vlm_gpt-4o-mini",
         bases=("nonukb",), note="non-UKB base only"),
    dict(name="vlm_gpt-5.3",           group="vlm",    run="vlm/runs/vlm_gpt-5.3",
         bases=("nonukb",), note="non-UKB base only"),
    dict(name="vlm_internvl3.5-38b",   group="vlm",    run="vlm/runs/vlm_internvl3.5-38b"),
    dict(name="vlm_llama-4-scout",     group="vlm",    run="vlm/runs/vlm_llama-4-scout"),
    dict(name="vlm_medgemma-27b",      group="vlm",    run="vlm/runs/vlm_medgemma-27b"),
    dict(name="vlm_qwen3.5-122b",      group="vlm",    run="vlm/runs/vlm_qwen3.5-122b"),
    dict(name="vlm_gemma-4-31b",       group="vlm",    run="vlm/runs/vlm_gemma-4-31b"),
    dict(name="vlm_llava-med",         group="vlm",    run="vlm/runs/vlm_llava-med"),
    dict(name="oracle_v4",             group="ceiling", run="oracle/runs/oracle_v4",
         short_mode="native",
         note="scored without the normalizer (native short_mode)"),
    dict(name="blind_gpt53",           group="floor",  run="blind/runs/blind_gpt53_full",
         short_mode="native",
         note="scored without the normalizer (native short_mode)"),

    dict(name="tp_glm-4.6v",           group="agent",  run="runs/tp_glm-4.6v",
         note="text-parsed tool calls; 20 terminal errors of 25,000"),
    dict(name="tp_medgemma-27b",       group="agent",  run="runs/tp_medgemma-27b",
         note="text-parsed tool calls; 0 terminal errors"),
    dict(name="tp_llama-4-scout",      group="agent",  run="runs/tp_llama-4-scout",
         note="text-parsed tool calls; 7 terminal errors of 25,000"),

    dict(name="loo_diagnosis_core",  group="ablation", run="runs/loo_diagnosis_core_gpt-5_3",
         bases=("full",), note="LOO: 10 AMD/DR/glaucoma classifiers removed; diagnosis_binary only"),
    dict(name="loo_diagnosis_panel", group="ablation", run="runs/loo_diagnosis_panel_gpt-5_3",
         bases=("full",), note="LOO: 8 panels + multi_disease removed; diagnosis_multiclass only"),
    dict(name="loo_grading",         group="ablation", run="runs/loo_grading_gpt-5_3",
         bases=("full",), note="LOO: 5 grading tools removed; severity only"),
    dict(name="loo_progression",     group="ablation", run="runs/loo_progression_gpt-5_3",
         bases=("full",), note="LOO: amd_progression_cox removed; progression only"),
    dict(name="loo_systemic",        group="ablation", run="runs/loo_systemic_gpt-5_3",
         bases=("full",), note="LOO: 2 systemic heads removed; systemic only"),
    dict(name="loo_demographics",    group="ablation", run="runs/loo_demographics_gpt-5_3",
         bases=("full",), note="LOO: 12 demographic tools removed; demographic only"),
    dict(name="loo_segmentation",    group="ablation", run="runs/loo_segmentation_gpt-5_3",
         bases=("full",), note="LOO: 4 segmentation tools removed; anat_quant_* only"),
]


def roster():
    for a in ROSTER:
        d = dict(bases=BASES, short_mode="normalized", note=None)
        d.update(a)
        yield d


def display_name(name: str) -> str:
    if name.startswith("tp_"):
        return f"agent(t) {name[3:]}"
    if name.startswith("react_"):
        return f"agent(r) {name[6:]}"
    return name
