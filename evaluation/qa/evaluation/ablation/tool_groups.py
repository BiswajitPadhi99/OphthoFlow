#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import urllib.request

GROUP_CONTENT = {
    "diagnosis_core":  ["diagnosis_binary"],
    "diagnosis_panel": ["diagnosis_multiclass"],
    "grading":      ["severity"],
    "progression":  ["progression"],
    "systemic":     ["systemic"],
    "demographics": ["demographic"],
    "segmentation": ["anat_quant_cupdisc", "anat_quant_lesion"],
    "rag":          None,
}

EXPECTED = {"diagnosis_core": 10, "diagnosis_panel": 8, "grading": 5, "progression": 1,
            "systemic": 2, "demographics": 12, "segmentation": 4, "basic_meta": 3,
            "generation": 5}

RULES = [
    ("basic_meta",   lambda n, t: n == "modality_detection" or n.endswith("_quality_assessment")),
    ("generation",   lambda n, t: "generation" in (t or "") or n.endswith("_generation")),
    ("segmentation", lambda n, t: "segmentation" in (t or "")),
    ("progression",  lambda n, t: "progression" in n or "survival" in (t or "")),
    ("systemic",     lambda n, t: "systemic" in n),
    ("grading",      lambda n, t: "severity" in n or n.endswith("_mmac")),
    ("demographics", lambda n, t: any(k in n for k in
                                      ("_age_", "_sex_", "_ethnicity_", "_race_"))),
    ("diagnosis_panel", lambda n, t: "multi_class_classification" in n or "multi_disease" in n),
    ("diagnosis_core",  lambda n, t: True),
]


def fetch(backend: str) -> list[dict]:
    d = json.load(urllib.request.urlopen(f"http://{backend}/tools", timeout=30))
    return d if isinstance(d, list) else d.get("tools", d)


def classify(tools: list[dict]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {g: [] for g, _ in RULES}
    for t in tools:
        n, task = t["tool_name"], t.get("task")
        for g, rule in RULES:
            if rule(n, task):
                groups[g].append(n)
                break
    return {g: sorted(v) for g, v in groups.items()}


def check(groups: dict[str, list[str]]) -> None:
    bad = {g: (len(groups[g]), EXPECTED[g]) for g in EXPECTED if len(groups[g]) != EXPECTED[g]}
    if bad:
        raise SystemExit(
            "GROUP SIZES DO NOT MATCH THE DESIGN — refusing to emit a map that would ablate the "
            f"wrong set.\n  got vs expected: {bad}\n"
            "  A tool was added/removed/renamed in the registry. Update RULES and EXPECTED "
            "together, and say so in the ablation README.")


def build(backend: str) -> dict:
    tools = fetch(backend)
    groups = classify(tools)
    check(groups)
    ablatable = sum(len(v) for g, v in groups.items() if g not in ("basic_meta", "generation"))
    return {"backend": backend, "n_registered": len(tools), "groups": groups,
            "n_ablatable_tools": ablatable, "group_content": GROUP_CONTENT}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="<host>:8951")
    ap.add_argument("--out", default="tool_groups.json")
    a = ap.parse_args()
    m = build(a.backend)
    for g, v in m["groups"].items():
        mark = "" if g in ("basic_meta", "generation") else "  <- ablated"
        print(f"{g:14s} {len(v):3d}{mark}")
        for n in v:
            print(f"                 {n}")
    print(f"\nregistered {m['n_registered']} · ablatable {m['n_ablatable_tools']} + RAG"
          f" · excluded {len(m['groups']['basic_meta'])} basic/meta + "
          f"{len(m['groups']['generation'])} generation")
    with open(a.out, "w") as fh:
        json.dump(m, fh, indent=2)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
