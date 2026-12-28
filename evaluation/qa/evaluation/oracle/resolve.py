#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import json
import re
from dataclasses import dataclass
from pathlib import Path

TOOL_INF = Path(_os.path.expandvars("${EYEAI_ROOT}/tools/inference"))

_PUNCT = re.compile(r"[^a-z0-9]+")
_PUNCT_KEEP_DOT = re.compile(r"[^a-z0-9.]+")
_WS = re.compile(r"\s+")


def norm(s) -> str:
    return _PUNCT.sub(" ", str(s).lower()).strip()


def norm_num(s) -> str:
    return _WS.sub(" ", _PUNCT_KEEP_DOT.sub(" ", str(s).lower())).strip()


@dataclass
class Resolution:
    value: object = None
    status: str = "ok"
    detail: str = ""


_NEG_EXACT = {"normal", "absent", "none", "healthy", "negative", "ungradable", "no"}


def polarity(s) -> int:
    n = norm(s)
    if not n:
        return 0
    if n in _NEG_EXACT:
        return -1
    head = n.split()[0]
    if head in ("no", "non", "not", "without"):
        return -1
    if head in ("un", "ungradable"):
        return -1
    return +1


def to_item_space(value, item, classes) -> Resolution:
    space = item.get("label_space") or item.get("options") or []
    if isinstance(value, set) or isinstance(value, (int, float)) or value is None:
        return Resolution(value)

    if item.get("style") == "Bin":
        q = norm(item.get("question", ""))
        asked, best = None, 0
        for c in classes or []:
            nc = norm(c)
            if nc and nc in q and len(nc) > best:
                asked, best = c, len(nc)
        if asked is not None:
            return Resolution("Yes" if norm(value) == norm(asked) else "No")
        p = polarity(value)
        if p:
            return Resolution("Yes" if p > 0 else "No")
        return Resolution(status="unmappable",
                          detail=f"Bin: question names neither class {classes}")

    sp = {norm(x): x for x in space}
    if not sp or norm(value) in sp:
        return Resolution(sp.get(norm(value), value))

    if len(space) == 2:
        pv = polarity(value)
        poles = {polarity(x): x for x in space}
        if pv and pv in poles and len(poles) == 2:
            return Resolution(poles[pv])
    return Resolution(status="unmappable",
                      detail=f"{value!r} has no counterpart in {list(space)[:4]}")


_YR = re.compile(r"(\d+(?:\.\d+)?)\s*year")


ABBREV = {"erm": "epiretinal membrane", "rvo": "retinal vein occlusion",
          "rao": "retinal artery occlusion", "vid": "vitreomacular interface disorder"}


def label_forms(lbl: str) -> set[str]:
    n = norm(lbl)
    forms = {n}
    if n in ABBREV:
        forms.add(norm(ABBREV[n]))
    return forms


def match_option(lbl: str, options) -> str | None:
    if not options:
        return None
    forms = label_forms(lbl)
    for o in options:
        no = norm(o)
        if no in forms or any(f == no for f in forms):
            return o
    for o in options:
        no = norm(o)
        for f in sorted(forms, key=len, reverse=True):
            if f and (f in no or no in f):
                return o
    return None


def concept_in_question(question: str, labels) -> str | None:
    q = norm(question)
    best, best_len = None, 0
    for l in labels or []:
        for f in label_forms(l):
            if f and f in q and len(f) > best_len:
                best, best_len = l, len(f)
    return best


_SINGLE_LABEL = ("by_index", "by_name", "by_synonym", "collapse_ukb")


def _concept_at(i: int, labels, strat: dict):
    gm = strat.get("gold_mapping") or {}
    s = strat["strategy"]
    if s == "by_index":
        return gm.get(str(i))
    if s == "collapse_ukb":
        return gm.get(str(i + strat["offset"]))
    if labels is None or i >= len(labels):
        return None
    lbl = labels[i]
    if s == "by_synonym":
        lbl = strat.get("synonyms", {}).get(lbl, lbl)
        return gm.get(lbl, lbl)
    return gm.get(lbl)


def _mcq_restricted(item: dict, out: dict, strat: dict):
    opts = item.get("options") or []
    probs = out.get("probs")
    if not opts or not probs:
        return None
    labels = out.get("labels")
    best, best_p = None, None
    for i, p in enumerate(probs):
        c = _concept_at(i, labels, strat)
        if c is None:
            continue
        hit = match_option(c, opts)
        if hit is not None and (best_p is None or p > best_p):
            best, best_p = hit, p
    return best


def resolve(item: dict, out: dict, strat: dict) -> Resolution:
    r = _resolve_concept(item, out, strat)
    if r.status != "ok":
        return r
    style = item.get("style")

    if style == "MCQ" and strat["strategy"] in _SINGLE_LABEL:
        pick = _mcq_restricted(item, out, strat)
        if pick is not None:
            return Resolution(pick)

    cut = strat.get("bin_cutoff_index")
    if style == "Bin" and cut is not None:
        i = out.get("pred_index")
        if i is None:
            return Resolution(status="tool_error", detail="no pred_index for a threshold Bin")
        return Resolution("Yes" if i >= cut else "No")

    if style == "Bin" and r.value in ("Yes", "No"):
        return r

    gm = strat.get("gold_mapping") or {}
    classes = [gm[k] for k in sorted(gm, key=lambda x: int(x))] if gm and all(
        str(k).lstrip("-").isdigit() for k in gm) else list(gm.values())
    return to_item_space(r.value, item, classes)


def _resolve_concept(item: dict, out: dict, strat: dict) -> Resolution:
    if out is None or out.get("error"):
        return Resolution(status="tool_error", detail=str((out or {}).get("error"))[:200])
    s = strat["strategy"]
    style = item.get("style")
    gm = strat.get("gold_mapping") or {}

    if s == "by_index":
        i = out.get("pred_index")
        if i is None:
            return Resolution(status="tool_error", detail="no pred_index")
        v = gm.get(str(i))
        return Resolution(v) if v is not None else Resolution(
            status="unmappable", detail=f"pred_index {i} not in gold_mapping")

    if s == "by_name":
        p = out.get("pred_label")
        v = gm.get(p)
        return Resolution(v) if v is not None else Resolution(
            status="unmappable", detail=f"pred_label {p!r} not in gold_mapping")

    if s == "by_synonym":
        p = out.get("pred_label")
        bridged = strat.get("synonyms", {}).get(p, p)
        v = gm.get(bridged, bridged)
        return Resolution(v) if v is not None else Resolution(
            status="unmappable", detail=f"pred_label {p!r} unbridgeable")

    if s == "collapse_ukb":
        i = out.get("pred_index")
        if i is None:
            return Resolution(status="tool_error", detail="no pred_index")
        code = str(i + strat["offset"])
        v = gm.get(code)
        return Resolution(v) if v is not None else Resolution(
            status="unmappable", detail=f"index {i} -> code {code} not in gold_mapping")

    if s in ("ml_fixed", "ml_open"):
        tgt = out.get("targets") or {}
        if not tgt:
            return Resolution(status="tool_error", detail="multilabel output carries no targets")
        raw = strat.get("threshold", 0.5)
        thr = (lambda k: raw.get(k, 0.5)) if isinstance(raw, dict) else (lambda k: raw)

        if s == "ml_fixed":
            name = strat["target"]
            p = tgt.get(name, tgt.get(name.lower()))
            if p is None:
                return Resolution(status="unmappable", detail=f"target {name!r} absent from output")
            om = strat.get("outcome_map") or {}
            hit = p >= thr(name)
            return Resolution(om.get("1" if hit else "0",
                                     "elevated risk" if hit else "not at elevated risk"))

        if style == "Multi":
            pos = [k for k, v in tgt.items() if v >= thr(k) and norm(gm.get(k, k)) != "normal"]
            opts = item.get("options") or []
            if opts:
                hits = {match_option(gm.get(k, k), opts) for k in pos}
                return Resolution({h for h in hits if h})
            return Resolution({norm(gm.get(k, k)) for k in pos})
        if style == "MCQ":
            opts = item.get("options") or []
            scored = [(v - thr(k), k) for k, v in tgt.items()
                      if match_option(gm.get(k, k), opts)]
            if not scored:
                return Resolution(status="unmappable",
                                  detail=f"no tool target maps into options {opts[:4]}")
            best = max(scored)[1]
            return Resolution(match_option(gm.get(best, best), opts))
        if style == "Bin":
            labs = list(tgt)
            c = concept_in_question(item.get("question", ""),
                                    [gm.get(l, l) for l in labs] + labs)
            if c is None:
                return Resolution(status="unmappable",
                                  detail="question names no concept this tool can predict")
            key = next((k for k in labs if gm.get(k, k) == c or k == c), None)
            if key is None:
                return Resolution(status="unmappable", detail=f"concept {c!r} not a target")
            return Resolution("Yes" if tgt[key] >= thr(key) else "No")
        pos = sorted(((v - thr(k), k) for k, v in tgt.items() if v >= thr(k)), reverse=True)
        return Resolution(gm.get(pos[0][1], pos[0][1]) if pos else "normal")

    if s == "regression":
        v = out.get("value")
        if v is None:
            return Resolution(status="tool_error", detail="no value")
        opts = item.get("options") or []
        return Resolution(_band(v, opts)) if opts else Resolution(v)

    if s == "seg_metric":
        mets = out.get("metrics") or {}
        if any(isinstance(v, dict) for v in mets.values()):
            return _lesion_regions(item, mets)
        v = mets.get("vertical_cdr", mets.get("cup_disc_ratio"))
        if v is None:
            return Resolution(status="tool_error",
                              detail=f"no cdr metric in {sorted(mets)[:6]}")
        if style == "Short":
            return Resolution(v)
        if style == "Bin":
            m = re.search(r"(above|greater than|over|beyond|exceed\w*|below|less than|under)"
                          r"\D{0,12}(\d*\.?\d+)", norm_num(item.get("question", "")))
            if not m:
                return Resolution(status="unmappable",
                                  detail="Bin cdr question states no comparison threshold")
            cut, direction = float(m.group(2)), m.group(1)
            hi = (direction in ("above", "greater than", "over", "beyond")
                  or direction.startswith("exceed"))
            return Resolution("Yes" if (v > cut if hi else v < cut) else "No")
        opts = item.get("options") or []
        return Resolution(_band(v, opts)) if opts else Resolution(v)

    if s == "survival":
        if out.get("risk_score") is None:
            return Resolution(status="tool_error", detail="no risk_score")
        if out.get("targets") is None:
            return Resolution(status="tool_error",
                              detail="tool returned no per-horizon decode — stale backend? "
                                     "rebuild reference/<tool>_coxref.json and restart it")
        H = _horizon_units(item)
        if H is None:
            return Resolution(status="unmappable", detail="no horizon stated in the question")
        key = f"{int(round(H / 2))}yr"
        if key not in out["targets"]:
            return Resolution(status="unmappable", detail=f"horizon {key} not decoded by the tool")

        if style == "MCQ":
            band = (out.get("risk_band") or {}).get(key)
            return Resolution(band) if band else Resolution(
                status="tool_error", detail=f"no risk_band for {key}")

        progresses = key in (out.get("predicted_labels") or [])
        if style == "Bin":
            return Resolution("Yes" if progresses else "No")
        return Resolution("will progress" if progresses else "will not progress")

    return Resolution(status="unmappable", detail=f"no handler for strategy {s!r}")


def _band(v: float, options) -> str:
    two, open_ended = [], None
    for o in options:
        nums = [float(x) for x in re.findall(r"\d*\.?\d+", str(o))]
        lo_s = str(o).lower()
        if len(nums) == 2:
            two.append((nums[0], nums[1], o))
            if nums[0] <= v <= nums[1]:
                return o
        elif len(nums) == 1:
            if ("greater" in lo_s or "above" in lo_s or ">" in lo_s) and v >= nums[0]:
                open_ended = open_ended or o
            if ("less" in lo_s or "below" in lo_s or "<" in lo_s) and v <= nums[0]:
                open_ended = open_ended or o
    if open_ended:
        return open_ended
    if two:
        return min(two, key=lambda t: min(abs(v - t[0]), abs(v - t[1])))[2]
    return options[0] if options else None


def _lesion_regions(item, mets) -> Resolution:
    q = norm(item.get("question", ""))
    cls = next((k for k in mets if isinstance(mets[k], dict) and norm(k) in q), None)
    if cls is None:
        return Resolution(status="unmappable",
                          detail=f"question names no lesion in {sorted(mets)}")
    opts = item.get("options") or item.get("label_space") or []
    hits = {match_option(r, opts) for r in (mets[cls].get("regions_involved") or [])}
    return Resolution({h for h in hits if h})


def _horizon_units(item) -> int | None:
    ys = _YR.findall(norm_num(item.get("question", "")))
    if not ys:
        ys = [m for o in (item.get("options") or []) for m in _YR.findall(norm_num(o))]
    return int(round(max(float(y) for y in ys) * 2)) if ys else None
