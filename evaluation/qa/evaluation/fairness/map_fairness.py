#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
sys.path.insert(0, str(EVAL / "results"))
import metric_lib as M

FAIR = Path(_os.path.expandvars("${EYEAI_DATA}/datasets/fairness_dataset/fairness_data.csv"))
ITEMS = EVAL.parent / "v1_selected" / "items.jsonl"

ARMS = [
    ("agent_gpt-5.3", "runs/agent_gpt-5.3", "full", "normalized"),
    ("vlm_gpt-5.3", "vlm/runs/vlm_gpt-5.3", "nonukb", "normalized"),
    ("blind_gpt53", "blind/runs/blind_gpt53_full", "full", "native"),
    ("oracle_v4", "oracle/runs/oracle_v4", "full", "native"),
]


def corpus_of(source_dataset: str) -> str | None:
    s = (source_dataset or "").lower()
    if s.startswith("areds"):
        return "AREDS"
    if s.startswith("ukb"):
        return "UKB_oct" if "_oct" in s else "UKB_cfp" if "_cfp" in s else None
    if s.startswith("ai_readi"):
        return "AI-READI"
    if s == "fairdomain_classification":
        return "FairDomain"
    if s == "fairdomain_slo":
        return None
    return {"brset": "BRSET", "mbrset": "mBRSET", "odir-5k": "ODIR-5k",
            "fairvision": "FairVision", "fairvision_slo": "FairVision_SLO",
            "harvard_gf": "Harvard_GF"}.get(s)


def load_demo():
    by_path = {}
    groups: dict = collections.defaultdict(list)
    for r in csv.DictReader(FAIR.open()):
        if r["image_path"]:
            by_path[r["image_path"]] = r
        if r["id"]:
            groups[(r["dataset"], r["id"])].append(r)
    by_dsid, ambiguous = {}, set()
    for k, rs in groups.items():
        if len({(x["age"], x["sex"], x["race"]) for x in rs}) == 1:
            by_dsid[k] = rs[0]
        else:
            ambiguous.add(k)
    return by_path, by_dsid, ambiguous


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="fail instead of skipping when an ambiguous id is hit")
    a = ap.parse_args()

    by_path, by_dsid, ambiguous = load_demo()
    items = [json.loads(l) for l in ITEMS.open()]
    src = {r["item_id"]: r["source_dataset"]
           for r in csv.DictReader((EVAL.parent / "v1_selected" / "items.csv").open())}

    mapped, how = {}, collections.Counter()
    hit_ambiguous = []
    for it in items:
        d = by_path.get(it.get("image_path"))
        key = "image_path"
        if d is None:
            corpus = corpus_of(src.get(it["item_id"], ""))
            iid = it.get("image_id")
            if corpus and iid:
                if (corpus, iid) in ambiguous:
                    hit_ambiguous.append((it["item_id"], corpus, iid))
                    how["ambiguous_refused"] += 1
                    continue
                d = by_dsid.get((corpus, iid))
                key = "corpus+id"
        if d is None:
            how["unmatched"] += 1
            continue
        how[key] += 1
        mapped[it["item_id"]] = {
            "item_id": it["item_id"], "image_id": it.get("image_id"),
            "content_type": it["content_type"], "style": it["style"],
            "split": it.get("split"), "modality": it.get("modality_resolved"),
            "demo_dataset": d["dataset"], "age": d["age"], "sex": d["sex"], "race": d["race"],
            "sex_source": d["sex_source"], "race_source": d["race_source"], "joined_on": key,
        }
    print(f"v1_selected {len(items):,} · mapped {len(mapped):,} ({len(mapped)/len(items):.1%})"
          f"  [{dict(how)}]")
    print(f"ambiguous (corpus,id) keys in the source table: {len(ambiguous):,}")
    if hit_ambiguous:
        print(f"REFUSED {len(hit_ambiguous)} item(s) whose (corpus,id) resolves to conflicting "
              f"demographics — never guessed:")
        for iid, c, i in hit_ambiguous[:5]:
            print(f"    {iid}  ->  ({c}, {i})")
        if a.strict:
            raise SystemExit("--strict: refusing to emit a map with ambiguous joins")
    if a.dry_run:
        return 0

    with (HERE / "v1_fairness_map.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(mapped.values()))))
        w.writeheader()
        w.writerows(mapped.values())

    out = HERE / "answers"
    out.mkdir(exist_ok=True)
    summary = []
    for name, run, base, mode in ARMS:
        recs, _ = M.load_arm(EVAL / run, base, mode)
        keep = [r for r in recs if r["item_id"] in mapped]
        with (out / f"{name}.jsonl").open("w") as fh:
            for r in keep:
                fh.write(json.dumps({
                    "item_id": r["item_id"], "content_type": r["content_type"],
                    "style": r["style"], "split": r["split"], "status": r["status"],
                    "hit": bool(r["hit"]), "unparseable": bool(r["unparseable"]),
                    "gold": r["gold"], "pred": r["pred"],
                }) + "\n")
        summary.append((name, base, len(recs), len(keep)))
        print(f"  {name:16s} base={base:7s} scored {len(recs):6,} · mapped {len(keep):6,}")

    L = ["# Fairness mapping — step 1", "",
         f"`v1_fairness_map.csv`: **{len(mapped):,} of {len(items):,}** benchmark items "
         f"({len(mapped)/len(items):.1%}) carry a demographic.", "",
         f"Joined on **`image_path`** for {how['image_path']:,} items and on the "
         f"**`(corpus, id)`** fallback for {how['corpus+id']:,}. "
         f"{how['unmatched']:,} items have no demographic source, and "
         f"{how['ambiguous_refused']:,} were skipped because their `(corpus, id)` resolves to "
         f"conflicting demographics.", "",
         "## Arm answers collected", "",
         "| arm | base | scored items | with demographics |", "|---|---|--:|--:|"]
    L += [f"| {n} | {b} | {s:,} | {k:,} |" for n, b, s, k in summary]
    L += ["", "`vlm_gpt-5.3` is scored on the non-UKB base (UKB images are not uploaded to a cloud",
          "API), so its mapped set excludes UKB.", ""]
    (HERE / "MAPPING.md").write_text("\n".join(L) + "\n")
    print(f"wrote {HERE}/v1_fairness_map.csv, answers/, MAPPING.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
