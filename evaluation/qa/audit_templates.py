from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_NAME = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--root=")), "ID")
SPLIT_DIR = HERE / ROOT_NAME

ABBREV = {
    "diabetic retinopathy": ["dr"],
    "no diabetic retinopathy": ["no dr"],
    "proliferative dr": ["pdr"],
    "age-related macular degeneration": ["amd", "armd"],
    "gradable": ["gradeable"],
    "ungradable": ["ungradeable", "not gradable"],
}

COHORT_NAMES = ["areds", "ukb", "uk biobank", "brset", "eyepacs", "jsiec", "rfmid", "mured",
                "odir", "octdl", "fairvision", "fairdomain", "harvard", "chaksu", "origa",
                "g1020", "hei-med", "e-ophtha", "airogs", "ddr", "mbrset", "drive", "fives"]

FABRICATED = [r"\b\d+\s*(?:year|yr|yo|y/o)\b", r"\bpatient is\b", r"\bhistory of\b",
              r"\bpresents with\b"]


def gold_vocab(entry: dict) -> list[str]:
    style = entry["style"]
    if style == "Bin":
        return []
    override = entry.get(f"{style.lower()}_label_space")
    if isinstance(override, list):
        return override
    space = entry.get("label_space")
    return space if isinstance(space, list) else []


def main() -> int:
    mapping = json.loads((SPLIT_DIR / "slot_fill_map.json").read_text())
    templates = list(csv.DictReader(open(HERE / "question_templates.csv", newline="")))

    pool: dict[tuple, list] = {}
    for t in templates:
        pool.setdefault((t["content_type"], t["style"]), []).append(t)

    findings, combos = [], 0
    for key, entry in mapping.items():
        slots = dict(entry.get("slots") or {})
        candidates = (entry.get("label_space") or [None]) if "CANDIDATE" in slots.values() \
            else [None]
        for t in pool.get((entry["content_type"], entry["style"]), []):
            for cand in candidates:
                stem = t["question"]
                for k, v in slots.items():
                    stem = stem.replace("{" + k + "}",
                                        cand if v == "CANDIDATE" and cand else str(v))
                stem = re.sub(r"^\(Yes/No\)\s*", "", stem)
                combos += 1
                low = stem.lower()

                for gold in gold_vocab(entry):
                    terms = [gold.lower()] + ABBREV.get(gold.lower(), [])
                    for term in terms:
                        if re.search(r"\b" + re.escape(term) + r"\b", low):
                            findings.append(("gold-in-stem", key, t["template_id"],
                                             f"gold={gold!r} matched={term!r}", stem))
                            break
                for name in COHORT_NAMES:
                    if re.search(r"\b" + re.escape(name) + r"\b", low):
                        findings.append(("cohort-name", key, t["template_id"], name, stem))
                for pat in FABRICATED:
                    if re.search(pat, low):
                        findings.append(("fabricated-attribute", key, t["template_id"],
                                         pat, stem))

    print(f"combinations audited: {combos}")
    print(f"findings: {len(findings)}")
    seen = set()
    for kind, key, tid, detail, stem in findings:
        if (kind, tid) in seen:
            continue
        seen.add((kind, tid))
        print(f"  [{kind}] {tid} ({key})\n      {detail}\n      {stem}")
    if findings:
        print("\nFAIL — fix the template or the slot value, then re-run.")
        return 1
    print("\nPASS — no leak survives any template x cell x candidate combination.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
