#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import collections
import glob
import importlib.util
import json
import re
import sys
from pathlib import Path

import yaml

LLM_EVAL = Path(__file__).resolve().parents[2]
TOOL_INF = Path(_os.path.expandvars("${EYEAI_ROOT}/tools/inference"))
OUT = Path(__file__).resolve().parent / "oracle_map.json"


def load_manifests() -> dict:
    man = {}
    for f in glob.glob(str(TOOL_INF / "manifests" / "*.yaml")):
        d = yaml.safe_load(open(f))
        if d and d.get("tool_name"):
            man[d["tool_name"]] = d
    return man


def load_cells() -> dict:
    cells = {}
    for root in ("ID", "OOD"):
        p = LLM_EVAL / root / "slot_fill_map.json"
        if p.exists():
            cells.update(json.load(p.open()))
    return cells


SYNONYM = {
    "good_quality": "gradable", "bad_quality": "ungradable",
    "good": "gradable", "bad": "ungradable",
}
ABBREV = {
    "erm": "epiretinal membrane",
    "rvo": "retinal vein occlusion",
    "rao": "retinal artery occlusion",
    "vid": "vitreomacular interface disorder",
}
OFFSET = {"cfp_ethnicity_classification": 1, "oct_ethnicity_classification": 1}

_SEV_BIN = re.compile(r"^severity_Bin_(.+)_\d{7}$")


def _load_referral_cutoffs():
    spec = importlib.util.spec_from_file_location(
        "v1_builder", LLM_EVAL / "v1_selected" / "build_v1_selection.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.REFERRAL_CUTOFF)


BIN_CUTOFF = _load_referral_cutoffs()


def check_bin_cutoffs(items_path=None):
    items_path = items_path or (LLM_EVAL / "v1_selected" / "items.jsonl")
    yes, no = collections.defaultdict(set), collections.defaultdict(set)
    with open(items_path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("content_type") != "severity" or r.get("style") != "Bin":
                continue
            m = _SEV_BIN.match(r["item_id"])
            if m:
                (yes if r["answer"] == "Yes" else no)[m.group(1)].add(int(r["gold_raw"]))
    bad = []
    for ds in sorted(set(yes) | set(no)):
        cut = BIN_CUTOFF.get(ds)
        if cut is None:
            bad.append(f"{ds}: severity/Bin cell has no declared referral cutoff")
            continue
        if yes[ds] and min(yes[ds]) < cut:
            bad.append(f"{ds}: gold says grade {min(yes[ds])} is referable but cutoff is {cut}")
        if no[ds] and max(no[ds]) >= cut:
            bad.append(f"{ds}: gold says grade {max(no[ds])} is NOT referable but cutoff is {cut}")
    if bad:
        raise SystemExit("declared referral cutoffs disagree with the benchmark gold:\n  "
                         + "\n  ".join(bad))
    return {ds: BIN_CUTOFF[ds] for ds in sorted(set(yes) | set(no))}
ML_FIXED = {"cfp_systemic_disease_prognosis_singlebinary",
            "oct_systemic_disease_prognosis_singlebinary"}


def strategy_for(cell_key: str, cell: dict, man: dict) -> dict:
    tool = cell.get("tool")
    gm = cell.get("gold_mapping") or {}
    out = {"cell": cell_key, "tool": tool, "content_type": cell.get("content_type"),
           "style": cell.get("style"), "dataset": cell.get("dataset")}
    if not tool:
        return {**out, "strategy": "UNRESOLVED", "reason": "cell names no tool"}
    d = man.get(tool)
    if not d:
        return {**out, "strategy": "UNRESOLVED", "reason": f"no manifest for {tool}"}

    if cell.get("style") == "Bin" and cell.get("dataset") in BIN_CUTOFF:
        out["bin_cutoff_index"] = BIN_CUTOFF[cell["dataset"]]

    otype = (d.get("output") or {}).get("type")
    labels = (d.get("output") or {}).get("labels")
    reject_label = (d.get("output") or {}).get("reject_label")
    idx_labels = [l for l in (labels or []) if l != reject_label] if reject_label else (labels or [])
    if reject_label:
        out["tool_reject_label"] = reject_label
    out["tool_output_type"] = otype

    if otype == "survival":
        ref = TOOL_INF / "reference" / f"{tool}_coxref.json"
        if not ref.exists():
            return {**out, "strategy": "UNRESOLVED",
                    "reason": f"survival tool with no coxref at {ref.name}"}
        return {**out, "strategy": "survival", "coxref": str(ref),
                "note": "tool ships per-horizon probability + threshold decision + risk band; "
                        "the resolver reads them (same fields the agent receives)"}

    if otype == "regression":
        return {**out, "strategy": "regression",
                "unit": (d.get("output") or {}).get("unit")}

    if otype and "segmentation" in str(otype):
        return {**out, "strategy": "seg_metric", "metric": "vertical_cdr"}

    thr = (d.get("output") or {}).get("threshold", 0.5)

    if otype == "multilabel":
        avail = {t.lower(): t for t in (labels or [])}
        if tool in ML_FIXED:
            tok = (cell.get("dataset") or "").rsplit("_", 1)[-1].lower()
            if tok in avail:
                return {**out, "strategy": "ml_fixed", "target": avail[tok], "threshold": thr,
                        "outcome_map": gm}
            if gm and set(gm) <= set(avail):
                pass
            else:
                return {**out, "strategy": "UNRESOLVED",
                        "reason": f"dataset suffix {tok!r} is not a tool target ({sorted(avail)}) "
                                  f"and gold keys {sorted(gm)[:6]} are not targets either"}
        return {**out, "strategy": "ml_open", "threshold": thr, "tool_labels": labels,
                "gold_mapping": gm,
                "note": "Multi=positive set | MCQ=argmax within item options | Bin=concept in question"}

    if not gm:
        return {**out, "strategy": "UNRESOLVED", "reason": "classification cell with no gold_mapping"}
    keys = list(gm.keys())
    numeric = all(str(k).lstrip("-").isdigit() for k in keys)
    if not numeric:
        tl = set(labels or [])
        bridged = {v for k, v in SYNONYM.items() if k in tl}
        unknown = [k for k in keys if k not in tl and k not in bridged]
        if not unknown and bridged & set(keys):
            return {**out, "strategy": "by_synonym", "gold_mapping": gm, "tool_labels": labels,
                    "synonyms": {k: v for k, v in SYNONYM.items() if k in tl}}
        return {**out, "strategy": "by_name", "gold_mapping": gm, "tool_labels": labels,
                "unmappable_gold_labels": unknown[:10],
                **({"warn": f"{len(unknown)}/{len(keys)} gold labels not emittable by the tool"}
                   if unknown else {})}
    idx = sorted(int(k) for k in keys)
    if labels and idx == list(range(len(idx_labels))):
        return {**out, "strategy": "by_index", "gold_mapping": gm, "tool_labels": labels}
    off = OFFSET.get(tool)
    if labels and off is not None and idx == list(range(off, len(idx_labels) + off)):
        collapsed = sorted(set(gm.values()))
        return {**out, "strategy": "collapse_ukb", "offset": off, "gold_mapping": gm,
                "tool_labels": labels, "collapses_to": collapsed,
                "note": f"{len(labels)} tool classes -> {len(collapsed)} gold classes"}
    return {**out, "strategy": "UNRESOLVED", "labels": labels, "gold_keys": keys,
            "reason": f"numeric gold keys {idx} do not index the tool's {len(idx_labels)} non-reject "
                      f"labels (of {len(labels or [])} total) and no documented offset exists for {tool}"}


def main() -> int:
    verified = check_bin_cutoffs()
    print(f"referral cutoffs verified against the gold: {verified}\n")
    man, cells = load_manifests(), load_cells()
    strat = {k: strategy_for(k, c, man) for k, c in cells.items()}
    by = collections.Counter(s["strategy"] for s in strat.values())
    print(f"cells: {len(cells)}   manifests: {len(man)}\n")
    print("  strategy assigned:")
    for k, v in by.most_common():
        print(f"    {k:14}{v:>5}")
    warns = [s for s in strat.values() if s.get("warn")]
    if warns:
        print(f"\n  WARNINGS ({len(warns)}) — mapping exists but is lossy:")
        for s in warns[:8]:
            print(f"    {s['cell'][:46]:48}{s['warn']}")
            if s.get("unmappable_gold_labels"):
                print(f"      e.g. gold labels the tool cannot emit: {s['unmappable_gold_labels'][:5]}")
    un = [s for s in strat.values() if s["strategy"] == "UNRESOLVED"]
    if un:
        print(f"\n  UNRESOLVED ({len(un)}) — these will NOT be scored until decided:")
        seen = set()
        for s in un:
            key = (s.get("tool"), s.get("reason", "")[:60])
            if key in seen:
                continue
            seen.add(key)
            print(f"    {str(s.get('tool')):46}{s.get('reason','')[:96]}")
    OUT.write_text(json.dumps(strat, indent=2, sort_keys=True))
    print(f"\n  wrote {OUT.name}  ({len(strat)} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
