#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import glob
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
REPORTS = EVAL / "results" / "reports"
BASELINE = "agent_gpt-5.3"
SEG = {"cfp_cup_disc_segmentation", "cfp_dr_lesion_segmentation",
       "cfp_vessel_segmentation", "slo_od_oc_segmentation"}

GROUPS = ["diagnosis_core", "diagnosis_panel", "grading", "progression",
          "systemic", "demographics", "segmentation"]
REMOVED = {"diagnosis_core": 10, "diagnosis_panel": 8, "grading": 5, "progression": 1,
           "systemic": 2, "demographics": 12, "segmentation": 4}

GROUP_DISPLAY = {"diagnosis_core": "diagnosis_binary", "diagnosis_panel": "diagnosis_multiclass"}


def gname(g):
    return GROUP_DISPLAY.get(g, g)


def pct(v):
    return f"{100*v:.1f}%" if isinstance(v, (int, float)) else "—"


def substitution(group: str, cap: int):
    files = glob.glob(str(EVAL / f"runs/loo_{group}_gpt-5_3/traces/*/*/trace.jsonl"))
    files += glob.glob(str(EVAL / f"runs/loo_{group}_gpt-5_3_s*/traces/*/*/trace.jsonl"))
    if not files:
        return None
    random.seed(0)
    sample = random.sample(files, min(cap, len(files)))
    tools = collections.Counter()
    segn = none = 0
    for tp in sample:
        called = set()
        try:
            for line in open(tp):
                e = json.loads(line)
                if e.get("type") == "tool_result":
                    called.add(e["tool"])
        except Exception:
            continue
        tools.update(called)
        segn += bool(called & SEG)
        none += not called
    n = len(sample)
    return {"n": n, "seg": segn / n, "none": none / n, "top": tools.most_common(4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", type=int, default=400)
    ap.add_argument("--out", type=Path, default=HERE / "ABLATION_SUMMARY.md")
    a = ap.parse_args()

    base = json.loads((REPORTS / f"{BASELINE}.json").read_text())["bases"]["full"]["by_content_type"]
    blind = json.loads((REPORTS / "blind_gpt53.json").read_text())["bases"]["full"]["by_content_type"]

    L = ["# Tool-availability ablation — summary", "",
         "Leave-one-out over the gpt-5.3 agent: one tool group removed, the agent re-run on the QA",
         f"that group answers, scored against **{BASELINE} with the full toolset on the identical",
         "items**.", "",
         "Both sides go through the SAME J1 normalizer and the SAME `score_arm.py`, so Short answers",
         "are resolved identically on each. All figures are the `all`-styles basis.", "",
         "*blind* = the same model with no image and no tools.", ""]

    rows, detail = [], []
    for g in GROUPS:
        f = REPORTS / f"loo_{g}.json"
        if not f.exists():
            continue
        abl = json.loads(f.read_text())["bases"]["full"]["by_content_type"]
        sub = substitution(g, a.traces)
        for ct in sorted(abl):
            A, B, Z = abl[ct], base.get(ct), blind.get(ct)
            if not B:
                continue
            d_acc = B["accuracy"] - A["accuracy"]
            head = (A["accuracy"] - Z["accuracy"]) if Z else None
            d_f1 = B["macro_f1"] - A["macro_f1"]
            rows.append(
                f"| `{gname(g)}` | {REMOVED[g]} | {ct} | {A['n']:,} | {pct(B['accuracy'])} | "
                f"{pct(A['accuracy'])} | **{100*d_acc:+.1f}** | {pct(B['macro_f1'])} | "
                f"{pct(A['macro_f1'])} | {100*d_f1:+.1f} | "
                f"{pct(B['unparseable'])} → {pct(A['unparseable'])} | "
                f"{pct(Z['accuracy']) if Z else '—'} | "
                f"{(f'{100*head:+.1f}' if head is not None else '—')} | "
                + (f"{pct(sub['seg'])} | {pct(sub['none'])} |" if sub else "— | — |"))
        if sub:
            detail.append(f"**`{gname(g)}`** — {sub['n']} traces sampled · calls a segmentation tool on "
                          f"{pct(sub['seg'])} of items · makes NO tool call on {pct(sub['none'])}")
            for t, v in sub["top"]:
                detail.append(f"  - `{t}` {v}" + ("  **(subprocess seg)**" if t in SEG else ""))
            detail.append("")

    L += ["| group | removed | content type | items | agent acc | ablated acc | drop (pp) | "
          "agent mF1 | ablated mF1 | ΔmF1 | unparseable | *blind* | ablated−blind | seg-subst | no tool |",
          "|---|--:|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|"] + rows
    L += ["", "## What the agent reached for instead", "",
          "Sampled from each ablated run's own traces.", ""] + detail
    a.out.write_text("\n".join(L) + "\n")
    i = next(k for k, s in enumerate(L) if s.startswith("| group |"))
    print("\n".join(L[i:i + 2 + len(rows)]))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
