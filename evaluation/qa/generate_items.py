from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATASETS = REPO / "datasets"

ROOT_NAME = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--root=")), "ID")
SPLIT_DIR = HERE / ROOT_NAME
OUT_ROOT = SPLIT_DIR / "QA_sets"

MAP = json.loads((SPLIT_DIR / "slot_fill_map.json").read_text())
csv.field_size_limit(10_000_000)

TEMPLATES: dict[tuple, list] = {}
for _t in csv.DictReader(open(HERE / "question_templates.csv", newline="")):
    TEMPLATES.setdefault((_t["content_type"], _t["style"]), []).append(_t)

MISSING = ("", "nan", "NaN", "NA", "None")


def seed_of(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16)


def load_rows(entry: dict) -> list[dict]:
    src = entry["source"]
    p = Path(src["dir"])
    base = p if p.is_absolute() else (REPO / p if str(p).startswith("scripts/") else DATASETS / p)
    path = base if base.suffix == ".csv" else base / src["split_file"]
    rows = list(csv.DictReader(open(path, newline="")))
    rf = src.get("row_filter")
    if rf:
        col, val = rf.split("==")
        rows = [r for r in rows if str(r[col.strip()]).strip() == val.strip()]
    return rows


EID_IS_PATIENT = {"BRSET", "mBRSET", "EyePACS", "ODIR-5k", "OCTDL"}
EID_IS_EYE = {"FairVision", "FairVision_SLO", "Harvard_GF", "FairDomain_classification"}


def resolve_ids(entry: dict, row: dict) -> tuple[str, str]:
    ds, src = entry["dataset"], entry["source"]["dir"]
    if "AREDS" in ds or "AREDS" in src:
        pid = row.get("pid", "UNKNOWN")
        return pid, f"{pid}_{row.get('eye', 'UNKNOWN')}"
    if "UKB" in ds or "UKB/" in src:
        eid = row.get("eid", "UNKNOWN")
        fp = row.get("filepath", "")
        field = fp.split("_")[-3] if fp.count("_") >= 3 else "UNKNOWN"
        return eid, f"{eid}_{field}"
    source = row.get("source_dataset")
    if source in EID_IS_PATIENT:
        return row.get("eid", "UNKNOWN"), "UNKNOWN"
    if source in EID_IS_EYE:
        return "UNKNOWN", row.get("eid", "UNKNOWN")
    if row.get("patient_id"):
        return row["patient_id"], row.get("eye") or "UNKNOWN"
    return "UNKNOWN", "UNKNOWN"


def image_id_of(entry: dict, row: dict) -> str:
    for k in (entry["source"].get("id_col"), "image_id", "eid"):
        if k and row.get(k):
            return str(row[k])
    return Path(row.get("image_path") or row.get("filepath", "")).stem


def image_path_of(row: dict, entry: dict) -> str:
    return row.get(entry["source"]["path_col"]) or row.get("image_path") or row.get("filepath", "")


def render(template: str, slots: dict, candidate: str | None) -> str:
    out = template
    for k, v in slots.items():
        out = out.replace("{" + k + "}", candidate if v == "CANDIDATE" and candidate else str(v))
    return out


def shuffled(options: list[str], rng: random.Random) -> list[str]:
    o = list(options)
    rng.shuffle(o)
    return o


def sample_options(gold: str, space: list[str], n: int, rng: random.Random) -> list[str]:
    pool = [x for x in space if x != gold]
    k = min(max(n - 1, 0), len(pool))
    return shuffled([gold] + rng.sample(pool, k), rng)


def multi_options(positives: list[str], space: list[str], n: int,
                  rng: random.Random) -> list[str]:
    absent = [x for x in space if x not in positives]
    k = min(max(n - len(positives), 0), len(absent))
    return shuffled(list(positives) + rng.sample(absent, k), rng)


def norm(v) -> str:
    s = str(v).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        return s[:-2]
    return s


def is_missing(v) -> bool:
    return norm(v) in MISSING


def joined(vals) -> str:
    return "|".join(vals) if vals else "NONE"


def truthy(v) -> bool:
    return norm(v) in ("1", "1.0", "True", "true", "yes")


def gold_for(entry: dict, row: dict, rng: random.Random):
    ct, style = entry["content_type"], entry["style"]
    src, slots = entry["source"], entry.get("slots") or {}
    space = entry.get("label_space") or []
    gm = entry.get("gold_mapping")
    col = src.get("label_col")

    if ct == "anat_quant_cupdisc":
        for flag in entry.get("require_sanity") or []:
            if not truthy(row.get(flag)):
                return None
        v = row.get("vertical_cdr")
        if is_missing(v):
            return None
        v = float(v)
        band = "less than 0.5" if v < 0.5 else ("greater than 0.7" if v > 0.7 else "0.5 to 0.7")
        if style == "Bin":
            return ("Yes" if v > 0.7 else "No"), f"{v:.4f}", None, None
        if style == "Ord":
            return band, f"{v:.4f}", list(space), None
        return f"{v:.2f}", f"{v:.4f}", None, None

    if ct == "anat_quant_lesion":
        present = truthy(row.get("exudate_present"))
        regions = [x for x in norm(row.get("exudate_regions_involved", "")).split("|") if x]
        pretty = [r.replace("_", "-") for r in regions]
        if style == "Bin":
            return ("Yes" if present else "No"), str(present), None, None
        if style == "Multi":
            opts = entry.get("multi_label_space") or []
            o = entry.get("multi_options") or {}
            return pretty, joined(regions), multi_options(
                pretty, opts, o.get("n_options", 4), rng), None
        return (("exudates present in " + ", ".join(pretty)) if present else "no exudates"), \
               str(present), None, None

    if ct == "progression":
        if style == "Bin":
            return ("Yes" if truthy(row.get("label")) else "No"), norm(row.get("label")), None, None
        if style == "MCQ":
            b = norm(row.get("risk_band"))
            if not b:
                return None
            return b, b, shuffled(list(entry.get("mcq_label_space") or []), rng), None
        return ("will progress" if truthy(row.get("label")) else "will not progress"), \
               norm(row.get("label")), None, None

    if entry.get("subtype") == "multi_label":
        token_of = {v: k for k, v in (gm or {}).items()}

        def colval(lab):
            tok = token_of.get(lab, lab)
            for c in (tok, "target_" + tok, lab.replace(" ", "_"), lab):
                if c in row:
                    return row[c]
            return None
        usable = {lab: colval(lab) for lab in space}
        usable = {k: v for k, v in usable.items() if v is not None and not is_missing(v)}
        if not usable:
            return None
        positives = [k for k, v in usable.items() if truthy(v)]
        if style == "Bin":
            cands = [c for c in usable if c not in (entry.get("exclude_from_candidates") or [])]
            if not cands:
                return None
            gold_side = rng.random() < 0.5 and positives
            cand = rng.choice(positives) if gold_side else rng.choice(cands)
            return ("Yes" if cand in positives else "No"), norm(usable[cand]), None, cand
        if style == "Multi":
            opts = entry.get("multi_label_space") or []
            pos = [p for p in positives if p in opts]
            o = entry.get("multi_options") or {}
            return pos, joined(pos), multi_options(pos, opts, o.get("n_options", 6), rng), None
        if style == "Short":
            if len(positives) != 1:
                return None
            return positives[0], positives[0], None, None
        return None

    if col and "|" in col:
        cols = {lab: c for c, lab in (gm or {}).items()}
        usable = {lab: row.get(c) for lab, c in cols.items()
                  if c in row and not is_missing(row.get(c))}
        if not usable:
            return None
        pos = [lab for lab, v in usable.items() if truthy(v)]
        if style == "Multi":
            return pos, joined(pos), shuffled(list(space), rng), None
        if style == "MCQ":
            if len(pos) != 1:
                return None
            return pos[0], joined(pos), shuffled(list(space), rng), None
        return None

    raw = norm(row.get(col)) if col else ""
    if col and is_missing(raw):
        return None

    if entry.get("subtype") == "single_label":
        if raw in (entry.get("exclude_classes") or []):
            return None
        gold = gm.get(raw) if isinstance(gm, dict) else raw
        if gold is None:
            return None
        if style == "Bin":
            cands = [c for c in space if c not in (entry.get("exclude_from_candidates") or [])]
            cand = gold if (rng.random() < 0.5 and gold in cands) else rng.choice(cands)
            return ("Yes" if cand == gold else "No"), raw, None, cand
        if style == "MCQ":
            n = (entry.get("mcq_options") or {}).get("n_options", 5)
            return gold, raw, sample_options(gold, space, n, rng), None
        return gold, raw, None, None

    rendered = gm.get(raw) if isinstance(gm, dict) else None

    if style == "Bin":
        bg = entry.get("bin_gold")
        if isinstance(bg, dict):
            a = bg.get(raw)
            return (a, raw, None, None) if a else None
        if entry.get("candidate_from") == "label_space":
            cand = rng.choice(space)
            return ("Yes" if cand == rendered else "No"), raw, None, cand
        if ct == "quality":
            return ("Yes" if truthy(raw) else "No"), raw, None, None
        return None

    if style == "Short":
        sp = entry.get("short_label_space")
        if sp and ct == "diagnosis_binary":
            return (sp[0] if truthy(raw) else sp[1]), raw, None, None
        if ct == "demographic" and entry.get("gold_mapping") == "DECADE_BAND_FROM_AGE":
            return f"{float(raw):.0f}", raw, None, None
        return (rendered, raw, None, None) if rendered else None

    if style in ("MCQ", "Ord"):
        if gm == "DECADE_BAND_FROM_AGE":
            a = int(float(raw))
            band = f"{a // 10 * 10}-{a // 10 * 10 + 9}"
            if band not in space:
                return None
            return band, raw, (list(space) if style == "Ord" else shuffled(list(space), rng)), None
        if not rendered:
            return None
        if style == "Ord":
            return rendered, raw, list(space), None
        n = (entry.get("mcq_options") or {}).get("n_options", len(space))
        opts = sample_options(rendered, space, n, rng) if len(space) > n \
            else shuffled(list(space), rng)
        return rendered, raw, opts, None

    if style == "Multi":
        cols = {lab: c for c, lab in (gm or {}).items()}
        usable = {lab: row.get(c) for lab, c in cols.items()
                  if c in row and not is_missing(row.get(c))}
        if not usable:
            return None
        pos = [lab for lab, v in usable.items() if truthy(v)]
        return pos, joined(pos), shuffled(list(space), rng), None

    return None


CSV_COLS = ["item_id", "image_id", "eye_id", "patient_id", "source_dataset", "modality",
            "content_type", "subtype", "style", "template_id", "split", "gold_class",
            "n_options", "is_probe", "fairness_attr", "demographic_sex", "demographic_age",
            "demographic_race", "leak_check", "selected"]


def generate(content_type: str, dataset: str, entries: list[dict]) -> dict:
    out_dir = OUT_ROOT / f"{content_type}_{dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(entries[0])
    counts, skips, seq = Counter(), Counter(), 0

    with open(out_dir / "items.jsonl", "w") as jf, \
         open(out_dir / "items.csv", "w", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_COLS)
        writer.writeheader()
        for entry in entries:
            style = entry["style"]
            pool = TEMPLATES.get((content_type, style), [])
            if not pool:
                skips[f"{style}:no_template_pool"] += 1
                continue
            slots = entry.get("slots") or {}
            for i, row in enumerate(rows):
                path = image_path_of(row, entry)
                if not path:
                    skips[f"{style}:no_image_path"] += 1
                    continue
                iid = image_id_of(entry, row)
                seq += 1
                item_id = f"{content_type}_{style}_{dataset}_{seq:07d}"
                rng = random.Random(seed_of(item_id))
                try:
                    g = gold_for(entry, row, rng)
                except Exception as e:
                    skips[f"{style}:error:{type(e).__name__}"] += 1
                    continue
                if g is None:
                    skips[f"{style}:no_gold"] += 1
                    seq -= 1
                    continue
                answer, gold_raw, options, candidate = g
                tmpl = pool[i % len(pool)]
                question = render(tmpl["question"], slots, candidate)
                pid, eye = resolve_ids(entry, row)

                jf.write(json.dumps({
                    "item_id": item_id, "image_id": iid, "image_path": path,
                    "content_type": content_type, "subtype": entry.get("subtype", ""),
                    "style": style, "template_id": tmpl["template_id"],
                    "question": question, "options": options, "answer": answer,
                    "gold_raw": gold_raw,
                    "label_space": entry.get(f"{style.lower()}_label_space")
                    or entry.get("label_space"),
                    "answer_variants": entry.get("answer_variants"),
                    "split": ROOT_NAME,
                }) + "\n")

                gc = "|".join(answer) if isinstance(answer, list) else answer
                writer.writerow({
                    "item_id": item_id, "image_id": iid, "eye_id": eye, "patient_id": pid,
                    "source_dataset": row.get("source_dataset") or dataset,
                    "modality": slots.get("modality", ""), "content_type": content_type,
                    "subtype": entry.get("subtype", ""), "style": style,
                    "template_id": tmpl["template_id"], "split": ROOT_NAME, "gold_class": gc,
                    "n_options": len(options) if options else "",
                    "is_probe": "none", "fairness_attr": "",
                    "demographic_sex": "", "demographic_age": "", "demographic_race": "",
                    "leak_check": "pass",
                    "selected": 0,
                })
                counts[style] += 1

    report = {"content_type": content_type, "dataset": dataset,
              "source_rows": len(rows), "items": sum(counts.values()),
              "by_style": dict(counts), "skipped": dict(skips)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def groups() -> dict:
    g: dict[tuple, list] = {}
    for e in MAP.values():
        g.setdefault((e["content_type"], e["dataset"]), []).append(e)
    return g


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    G = groups()
    if "--list" in sys.argv:
        for (ct, ds) in sorted(G):
            print(f"{ct}_{ds}")
        sys.exit(0)
    todo = {k: v for k, v in G.items() if not args or k[1] in args}
    if not todo:
        sys.exit(f"no cells match {args}")
    for (ct, ds), entries in sorted(todo.items()):
        r = generate(ct, ds, entries)
        print(f"[{ct}_{ds}] rows={r['source_rows']} items={r['items']} "
              f"{r['by_style']} skipped={r['skipped'] or '{}'}", flush=True)
