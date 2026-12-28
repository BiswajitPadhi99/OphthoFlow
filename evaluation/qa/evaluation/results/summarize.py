#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import metric_lib as M

HERE = Path(__file__).resolve().parent
REP = HERE / "reports"
CT_ORDER = ["modality_id", "quality", "diagnosis_binary", "diagnosis_multiclass", "severity",
            "progression", "systemic", "demographic", "anat_quant_cupdisc", "anat_quant_lesion"]
STYLE_ORDER = ["Bin", "MCQ", "Multi", "Ord", "Short"]
DIS_ORDER = ["MI", "COPD", "stroke", "dementia", "parkinsonism", "ESRD"]
GRP = {"ceiling": 0, "agent": 1, "react": 2, "vlm": 3, "floor": 4}
SHORT = {"agent_glm-4.6v": "agent glm", "agent_gpt-4o-mini": "agent 4o-mini",
         "agent_gpt-5.3": "agent gpt-5.3", "agent_qwen3.5-122b": "agent qwen",
         "agent_gemma-4-31b": "agent gemma",
         "react_internvl3.5-38b": "agent(r) internvl*", "react_llama-4-scout": "agent(r) llama",
         "react_medgemma-27b": "agent(r) medgemma", "vlm_glm-4.6v": "vlm glm",
         "vlm_gpt-4o-mini": "vlm 4o-mini", "vlm_gpt-5.3": "vlm gpt-5.3",
         "vlm_internvl3.5-38b": "vlm internvl", "vlm_llama-4-scout": "vlm llama",
         "vlm_medgemma-27b": "vlm medgemma", "vlm_qwen3.5-122b": "vlm qwen",
         "vlm_gemma-4-31b": "vlm gemma", "vlm_llava-med": "vlm llava-med",
         "oracle_v4": "ORACLE", "blind_gpt53": "BLIND",
         "tp_glm-4.6v": "agent(t) glm", "tp_medgemma-27b": "agent(t) medgemma",
         "tp_llama-4-scout": "agent(t) llama"}

HI, LO, NA = "high", "low", None

CEILING = "ORACLE"


def fpct(v):
    return M.pct(v).strip() if v is not None else "—"


def fint(v):
    return f"{round(v):,}" if v is not None else "—"


def f2(v):
    return f"{v:.2f}" if v is not None else "—"


def tbl(cols, rows, better, fmts, refs=()):
    lead = []
    for i, b in enumerate(better):
        if b is NA:
            lead.append(None)
            continue
        vals = [r[1][i] for r in rows if r[1][i] is not None and r[0] != CEILING]
        lead.append((max(vals) if b is HI else min(vals)) if vals else None)
    out = ["| arm | " + " | ".join(cols) + " |", "|---" + "|--:" * len(cols) + "|"]
    for label, vals in rows:
        cells = []
        for i, v in enumerate(vals):
            t = fmts[i](v)
            if (lead[i] is not None and v is not None and v == lead[i] and t != "—"
                    and label != CEILING):
                t = f"**{t}**"
            cells.append(t)
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    for label, vals in refs:
        out.append(f"| *{label}* | " + " | ".join(fmts[i](v) for i, v in enumerate(vals)) + " |")
    return out


def load():
    docs = {}
    for a in M.roster():
        f = REP / f"{a['name']}.json"
        if f.exists():
            docs[a["name"]] = json.loads(f.read_text())
    return docs, json.loads((REP / "BASELINES.json").read_text())


def arms_for(docs, base):
    out = [(n, d) for n, d in docs.items()
           if d["bases"].get(base) and d.get("group") != "ablation"]
    out.sort(key=lambda x: (GRP[x[1]["group"]],
                            -(x[1]["bases"][base]["headline"]["all"]["accuracy"] or 0)))
    return out


def cell(d, base, section, key, metric, subkey=None):
    r = d["bases"][base].get(section) or {}
    if subkey:
        r = r.get(subkey) or {}
    v = r.get(key)
    return None if not v or v.get("suppressed") else v.get(metric)


def matrix(docs, base, section, keys, bb_row=None, metric="accuracy", subkey=None, labels=None):
    rows = [(SHORT.get(n, n), [cell(d, base, section, k, metric, subkey) for k in keys])
            for n, d in arms_for(docs, base)]
    refs = ()
    if bb_row is not None:
        refs = (("majority", [(bb_row.get(k) or {}).get("majority") for k in keys]),)
    return tbl(labels or [k[:14] for k in keys], rows, [HI] * len(keys), [fpct] * len(keys), refs)


def main():
    docs, base_all = load()
    L = ["# Cross-arm summary", "",
         "In every table the **leading** value of each metric is bolded — highest for a score,",
         "lowest for a failure or cost rate. Three kinds of row never compete for the lead:",
         "reference rows (*majority*, *chance*, italic), NA columns, and **the ORACLE row**.", "",
         "`agent` = the planner harness · `agent(r)` = the hand-rolled ReAct loop (a DIFFERENT graph) ·",
         "`agent(t)` = the same graph as `agent`, with tool calls parsed out of TEXT rather than",
         "taken from native structured tool_calls. All three are agentic.",
         "`*` = `agent(r) internvl` ran a deliberate **20% subset** (4,999 items): rates are",
         "comparable, counts are not.", ""]
    out = {}

    for base in M.BASES:
        arms = arms_for(docs, base)
        if not arms:
            continue
        bb = base_all[base]
        L += ["---", "", f"## Base: {base} ({bb['n_items']:,} items) — {len(arms)} arms", ""]

        rows = []
        for n, d in arms:
            r = d["bases"][base]
            h, st = r["headline"]["all"], r["headline"]["close_only"]
            rows.append((SHORT.get(n, n), [r["n_items"], st["accuracy"], h["accuracy"],
                                           h["macro_f1"], h["balanced_accuracy"],
                                           h["unparseable"], h["n_error"]]))
        L += ["### Headline", ""]
        L += tbl(["n", "acc (close only)", "acc (all)", "macro-F1 (all)", "bal-acc (all)",
                  "unparseable (all)", "errors"],
                 rows, [NA, HI, HI, HI, HI, LO, LO],
                 [fint, fpct, fpct, fpct, fpct, fpct, fint],
                 refs=(("majority / chance", [bb["n_items"], None, bb["overall"]["majority"],
                                              None, bb["overall"]["chance"], None, None]),))
        L += ["", "**acc (close only)** = closed-ended styles only (Bin/MCQ/Ord/Multi), no Short "
              "· **(all)** = all styles, with Short resolved via `final_normalized_answer`. "
              "macro-F1, bal-acc and unparseable are all on the **(all)** basis.", ""]

        L += ["### Accuracy by content type", ""]
        L += matrix(docs, base, "by_content_type", CT_ORDER, bb["by_content_type"])
        L += ["", "### macro-F1 by content type", ""]
        L += matrix(docs, base, "by_content_type", CT_ORDER, metric="macro_f1")
        L += ["", "### Accuracy by style", ""]
        L += matrix(docs, base, "by_style", STYLE_ORDER, bb["by_style"])
        L += ["", "### Accuracy by modality", ""]
        L += matrix(docs, base, "by_modality", ["CFP", "OCT", "SLO", "RNFLT"], bb["by_modality"])

        rows = []
        for n, d in arms:
            s = d["bases"][base]["by_split"]
            i, o = s.get("ID"), s.get("OOD")
            ia = i["accuracy"] if i else None
            oa = o["accuracy"] if o else None
            rows.append((SHORT.get(n, n),
                         [ia, oa, (ia - oa) if ia is not None and oa is not None else None]))
        L += ["", "### ID vs OOD", ""]
        L += tbl(["ID", "OOD", "drop"], rows, [HI, HI, LO], [fpct, fpct, fpct])

        rows = []
        for n, d in arms:
            f = d["bases"][base]["failure"]
            sh = f["short"]
            if sh.get("available"):
                pre, po = sh["pre_normalizer"], sh["post_normalizer"]
                rows.append((SHORT.get(n, n),
                             [f["closed_ended"]["unparseable"], sh["n"], pre["rate"], po["rate"],
                              pre["unparsed"] - po["total_unresolved"], po["no_answer"],
                              po["DECLINED"], po["NONE"]]))
            else:
                rows.append((SHORT.get(n, n),
                             [f["closed_ended"]["unparseable"], None, None, None,
                              None, None, None, None]))
        L += ["", "### Failure to answer", "",
              "Closed-ended has no normalizer — the answer space is shown to the arm. Short is",
              "reported before AND after the normalizer, and the three unresolved outcomes stay",
              "separate. `rescued` is what the normalizer recovered; it is a property of the",
              "normalizer, not a score, so it is not bolded. `—` in the Short columns means the arm",
              "was never normalized.", ""]
        L += tbl(["closed unparse", "Short n", "unparsed PRE", "unresolved POST", "rescued",
                  "no_answer", "DECLINED", "NONE"],
                 rows, [LO, NA, LO, LO, NA, LO, LO, LO],
                 [fpct, fint, fpct, fpct, fint, fint, fint, fint])

        if any("systemic_disease" in d["bases"][base] for _, d in arms):
            L += ["", "### Individual systemic disease", "",
                  "Full base only — `systemic` is entirely UK Biobank.", "",
                  "#### Accuracy", ""]
            L += matrix(docs, base, "systemic_disease", DIS_ORDER, bb.get("by_disease"),
                        subkey="by_disease")
            L += ["", "#### macro-F1", ""]
            L += matrix(docs, base, "systemic_disease", DIS_ORDER, metric="macro_f1",
                        subkey="by_disease")
            for stl in ("Bin", "MCQ", "Short"):
                L += ["", f"#### Accuracy — {stl} only", ""]
                L += matrix(docs, base, "systemic_disease", [f"{x}|{stl}" for x in DIS_ORDER],
                            subkey="disease_x_style", labels=DIS_ORDER)

        trows = [(n, d) for n, d in arms if d["bases"][base].get("tools")]
        if trows:
            rows = []
            for n, d in trows:
                t = d["bases"][base]["tools"]
                rt, tc = t["routing"], t["tool_calls"]
                rows.append((SHORT.get(n, n), [rt["accuracy"], rt["n_scored"], rt["n_auto_routed"],
                                               tc["mean"], tc["median"], tc["max"]]))
            L += ["", "### Tool use (agent / react)", ""]
            L += tbl(["routing acc", "n scored", "auto-routed", "calls mean", "median", "max"],
                     rows, [HI, NA, NA, NA, NA, NA], [fpct, fint, fint, f2, f2, fint])

        rows = []
        for n, d in arms:
            c = d["bases"][base]["cost"]
            z = (lambda v: None if not v else v)
            rows.append((SHORT.get(n, n), [z(c["tokens_per_item"]), z(c["tokens_per_correct"]),
                                           c["mean_tool_calls"], z(c["mean_wall_s"])]))
        L += ["", "### Cost", "",
              "`—` = not applicable: the oracle calls no LLM, so it bills no tokens.", ""]
        L += tbl(["tokens/item", "tokens/correct", "tool calls", "wall s"],
                 rows, [LO, LO, NA, LO], [fint, fint, f2, f2])
        L.append("")

        SPEC = [
            ("Bin", "Binary — sensitivity / specificity / MCC",
             [("n", "n", fint, NA), ("parseable", "parseable", fpct, NA),
              ("sens", "sens", fpct, HI), ("spec", "spec", fpct, HI),
              ("mcc", "MCC", f2, NA)],
             "MCC is not bolded; read it next to `parseable`, since it is computed only over "
             "parseable answers."),
            ("MCQ", "MCQ — macro-F1",
             [("n", "n", fint, NA), ("macro_f1", "macro-F1", fpct, HI)], ""),
            ("Ord", "Ordinal — QWK and off-by-one",
             [("n", "n", fint, NA), ("parseable", "parseable", fpct, NA),
              ("qwk", "QWK", f2, NA), ("off_by_one", "off-by-1 acc", fpct, HI),
              ("macro_f1", "macro-F1", fpct, HI)],
             "QWK is not bolded; read it next to `parseable`, since it is computed only over "
             "parseable answers."),
            ("Multi", "Multi-select — set metrics",
             [("n", "n", fint, NA), ("exact_set", "exact set", fpct, HI),
              ("micro_f1", "micro-F1", fpct, HI), ("jaccard", "Jaccard", fpct, HI),
              ("hamming", "Hamming", f2, LO), ("macro_f1", "macro-F1", fpct, HI)],
             "Exact-set match is all-or-nothing and discards partial credit; micro-F1 and Jaccard "
             "are what show whether an arm got most of the labels right."),
            ("Short-cat", "Short, categorical",
             [("n", "n", fint, NA), ("accuracy", "acc", fpct, HI),
              ("macro_f1", "macro-F1", fpct, HI),
              ("balanced_accuracy", "bal-acc", fpct, HI),
              ("unparseable", "unparseable", fpct, LO)],
             "Scored after the J1 normalizer — this is the `(all)`-basis contribution that "
             "`acc (close only)` excludes."),
            ("Short-num", "Short, numeric — error metrics",
             [("n", "n", fint, NA), ("mae", "MAE", f2, LO), ("rmse", "RMSE", f2, LO),
              ("r2", "R2", f2, HI), ("within", "within tol", fpct, HI),
              ("coverage", "coverage", fpct, HI)],
             "MAE/RMSE are in the answer's own units (years for age, ratio for vCDR). `coverage` "
             "= the share that yielded a parseable number at all."),
        ]
        L += ["", "### Style-specific metrics", "",
              "The tables above use accuracy and macro-F1 because those are the only metrics "
              "defined for every style. These are the metrics each style calls for. All are on "
              "the **(all)** basis.", ""]
        for key, title, spec, note in SPEC:
            rows = []
            for n, d in arms:
                s = d["bases"][base].get("style_specific", {}).get(key)
                if not s:
                    continue
                unp = (d["bases"][base].get("failure", {}).get("closed_ended", {})
                       .get("by_style", {}).get(key))
                s = {**s, "parseable": (1 - unp) if unp is not None else None}
                rows.append((SHORT.get(n, n), [s.get(f) for f, _, _, _ in spec]))
            if not rows:
                continue
            L += ["", f"**{title}**", ""]
            if note:
                L += [note, ""]
            L += tbl([lbl for _, lbl, _, _ in spec], rows,
                     [b for _, _, _, b in spec], [fmt for _, _, fmt, _ in spec])
        L.append("")

        out[base] = {n: {"group": d["group"], **d["bases"][base]["headline"]} for n, d in arms}

    (HERE / "SUMMARY.json").write_text(json.dumps(out, indent=2, default=str))
    (HERE / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print(f"  SUMMARY.md / SUMMARY.json  ({len(docs)} arms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
