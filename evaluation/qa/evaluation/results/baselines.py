#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import metric_lib as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports"
OUT.mkdir(exist_ok=True)
CT_ORDER = ["modality_id", "quality", "diagnosis_binary", "diagnosis_multiclass", "severity",
            "progression", "systemic", "demographic", "anat_quant_cupdisc", "anat_quant_lesion"]


def recs_for(base):
    out = []
    for it in M.items_for(base).values():
        out.append(dict(
            item_id=it["item_id"], content_type=it["content_type"], style=it["style"],
            split=it["split"], gold=it["answer"], gold_norm=M.norm(it["answer"]),
            options=it.get("options"), label_space=it.get("label_space"),
            modality=it.get("modality_resolved"), disease=M.disease_of(it),
            dataset=M.dataset_of(it["item_id"], it["content_type"], it["style"]),
            numeric=it["style"] == "Short" and M.is_numeric_gold(it["answer"]),
            status="ok", hit=False,
        ))
    return out


def block(g):
    if not g:
        return None
    d = {"n": len(g), "majority": M.majority_of(g), "chance": M.chance(g)}
    if all(r["style"] == "Multi" for r in g):
        d["always_empty"] = sum(1 for r in g if not M.to_set(r["gold"])) / len(g)
    return d


def by(recs, keyfn, order=None):
    grp = M.group(recs, keyfn)
    keys = order or sorted(grp, key=lambda k: -len(grp[k]))
    return {str(k): block(grp[k]) for k in keys if k in grp}


def main():
    doc, L = {}, ["# Dataset baselines — majority and chance", "",
                  "Properties of the **benchmark**, not of any arm. Computed once",
                  "per level per base; every arm's accuracy is read against the majority floor here",
                  "and every balanced accuracy against chance.", ""]
    for base in M.BASES:
        r = recs_for(base)
        doc[base] = {
            "n_items": len(r),
            "overall": block(r),
            "by_style": by(r, lambda x: x["style"]),
            "by_content_type": by(r, lambda x: x["content_type"], CT_ORDER),
            "by_split": by(r, lambda x: x["split"], ["ID", "OOD"]),
            "by_modality": by(r, lambda x: x["modality"], ["CFP", "OCT", "SLO", "RNFLT"]),
            "ct_x_style": by(r, lambda x: f"{x['content_type']}|{x['style']}"),
            "ct_x_style_x_split": by(r, lambda x: f"{x['content_type']}|{x['style']}|{x['split']}"),
            "by_cell": by(r, lambda x: f"{x['dataset']}::{x['content_type']}::{x['style']}"),
            "by_disease": by([x for x in r if x["disease"]], lambda x: x["disease"]),
        }
        L += [f"---", "", f"## Base: {base} ({len(r):,} items)", ""]
        for title, key in [("Overall", None), ("By style", "by_style"),
                           ("By content type", "by_content_type"), ("By split", "by_split"),
                           ("By modality", "by_modality"), ("Systemic disease", "by_disease")]:
            data = {"overall": doc[base]["overall"]} if key is None else doc[base][key]
            if not data:
                continue
            L += [f"### {title}", "", "| level | n | majority | chance |", "|---|--:|--:|--:|"]
            for k, v in data.items():
                if v:
                    L.append(f"| {k} | {v['n']:,} | {M.pct(v['majority'])} | {M.pct(v['chance'])} |")
            L.append("")
        me = doc[base]["by_style"].get("Multi")
        if me and me.get("always_empty") is not None:
            L += [f"**Multi always-empty floor: {M.pct(me['always_empty']).strip()}**", ""]
    (OUT / "BASELINES.json").write_text(json.dumps(doc, indent=2))
    (OUT / "BASELINES.md").write_text("\n".join(L) + "\n")
    for b in M.BASES:
        o = doc[b]["overall"]
        print(f"  {b:7} n={doc[b]['n_items']:>6,} majority={M.pct(o['majority']).strip()} "
              f"chance={M.pct(o['chance']).strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
