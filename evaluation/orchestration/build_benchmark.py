#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
import argparse, glob, json, os, random, re, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLM = Path(_os.path.expandvars("${EYEAI_ROOT}/evaluation/qa"))
ORACLE_MAP = LLM / "evaluation/oracle/oracle_map.json"
QA_SETS = LLM / "ID/QA_sets"
TOOL_INFERENCE = _os.path.expandvars("${EYEAI_ROOT}/tools/inference")

SEED = 42
PER_UNIT = 200
OVERSAMPLE = 3

CONTENT_TYPES = ["anat_quant_cupdisc", "anat_quant_lesion", "diagnosis_binary",
                 "diagnosis_multiclass", "modality_id", "progression", "quality",
                 "severity", "systemic", "demographic"]

AUX = re.compile(r"(_age_regression|_sex_classification|_ethnicity_classification|"
                 r"_race_classification|systemic_disease_prognosis|2oct_generation|"
                 r"2cfp_generation|2slo_generation|2rnflt_generation|vessel_segmentation)")

GATE_SPEC = {
    "D1": ("CFP_DR", ["negative", "positive"]),
    "D2": ("CFP_DR", ["negative", "positive"]),
    "D3": ("CFP_DR", ["negative", "positive"]),
    "D4": ("CFP_DR", ["negative", "positive"]),
    "D5": ("CFP_DR", ["negative", "positive"]),
    "D6": ("AREDS_amd_severity_12class", ["negative", "positive"]),
    "D7": ("AREDS_amd_severity_12class", ["negative", "pre_late", "late"]),
    "D8": ("AREDS_amd_severity_12class", ["negative", "pre_late", "late"]),
    "D9": ("AREDS_amd_severity_12class", ["negative", "pre_late", "late"]),
    "D10": ("OCT_AMD", ["negative", "positive"]),
    "D11": ("SLO_AMD", ["negative", "positive"]),
}


def cond_holds(cond: str, branch: str) -> bool:
    if cond == "positive":
        return branch in ("positive", "pre_late", "late")
    if cond == "pre_late":
        return branch == "pre_late"
    raise ValueError(f"unknown gate condition {cond!r}")


_TOOL = re.compile(r"`([a-z0-9_]+)`")


def _clean(cell: str) -> str:
    cell = cell.replace("**", "")
    return re.sub(r"\(([^)]*)\)", "", cell)


def _parse_sequence(cell: str):
    cell = _clean(cell)
    tools, hard, soft, kb = [], [], [], False
    for group in cell.split("∥"):
        prev, prev_op = None, None
        for m in re.finditer(r"(`[a-z0-9_]+`|\bKB\b)((?:\s*⟸\s*[a-z_-]+)?)", group):
            token, gate_txt = m.group(1), m.group(2)
            before = group[:m.start()]
            op = "→" if before.rstrip().endswith("→") else ("⇢" if before.rstrip().endswith("⇢") else None)
            if token == "KB":
                kb = True
                prev, prev_op = None, None
                continue
            name = token.strip("`")
            gate = gate_txt.split("⟸")[-1].strip().replace("-", "_") if gate_txt.strip() else None
            if prev is not None and op:
                (hard if op == "→" else soft).append([prev, name])
            tools.append({"name": name, "gate": gate})
            prev, prev_op = name, op
    return tools, hard, soft, kb


def stage_spec(args):
    sys.path.insert(0, TOOL_INFERENCE)
    import registry
    known = {t.tool_name for t in registry.list_tools()}

    md = (HERE / "ophthoflow_orchestration_scenarios_final.md").read_text()
    scen, problems = {}, []
    for line in md.splitlines():
        m = re.match(r"\|\s*([CND]\d+)\s*\|([^|]*)\|(.*)", line)
        if not m:
            continue
        sid, title, rest = m.group(1), m.group(2).strip(), m.group(3)
        parts = [p.strip() for p in rest.split("|")]
        seq_cell, modality, calls_cell = parts[0], parts[1], parts[2]
        tools, hard, soft, kb = _parse_sequence(seq_cell)
        for t in tools:
            if t["name"] not in known:
                problems.append(f"{sid}: unknown tool {t['name']}")

        stated = re.findall(r"\d+", calls_cell)
        n_parsed = len(tools)
        if "–" in calls_cell or "-" in calls_cell.replace(" + KB", ""):
            lo, hi = int(stated[0]), int(stated[1])
            if not (lo <= n_parsed <= hi):
                problems.append(f"{sid}: parsed {n_parsed} tools, table says {calls_cell}")
        elif stated and int(stated[0]) != n_parsed:
            problems.append(f"{sid}: parsed {n_parsed} tools, table says {calls_cell}")
        if kb != ("KB" in calls_cell):
            problems.append(f"{sid}: KB parse {kb} vs table {calls_cell!r}")

        anchor = [t["name"] for t in tools if not AUX.search(t["name"])]
        scen[sid] = {"scenario_id": sid, "title": title, "modality": modality,
                     "category": "conditional" if sid.startswith("D") else
                                 ("chain" if sid.startswith("C") else "n_part"),
                     "tools": tools, "anchor_chain": anchor,
                     "hard_order": hard, "soft_order": soft, "kb_required": kb,
                     "branches": GATE_SPEC[sid][1] if sid in GATE_SPEC else [None],
                     "gate_dataset": GATE_SPEC[sid][0] if sid in GATE_SPEC else None}

    import csv as _csv
    csv_ids = {r["scenario_id"] for r in
               _csv.DictReader(open(HERE / "orchestration_question_templates.csv"))}
    if csv_ids != set(scen):
        problems.append(f"table vs CSV mismatch — table-only {sorted(set(scen) - csv_ids)}, "
                        f"CSV-only {sorted(csv_ids - set(scen))}")
    if problems:
        print("SPEC VALIDATION FAILED:")
        for p in problems:
            print("  ", p)
        sys.exit(1)

    (HERE / "scenarios.json").write_text(json.dumps(scen, indent=2))
    n_units = sum(len(s["branches"]) for s in scen.values())
    print(f"scenarios.json written: {len(scen)} scenarios, {n_units} draw units, "
          f"{n_units * PER_UNIT} items planned")
    print("all tool names validated against the registry; parsed call counts match the table")


def _dataset_of(dirname: str) -> str:
    for c in CONTENT_TYPES:
        if dirname.startswith(c + "_"):
            return dirname[len(c) + 1:]
    return dirname


def _renderable(path: str) -> str:
    if path.endswith(".npy"):
        png = path[:-4] + ".png"
        if os.path.exists(png):
            return png
    return path


def load_pools():
    pools = defaultdict(dict)
    for d in sorted(glob.glob(str(QA_SETS / "*"))):
        ds = _dataset_of(os.path.basename(d))
        for f in glob.glob(d + "/*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                r["image_path"] = _renderable(r["image_path"])
                pools[ds].setdefault(r["image_path"], {
                    "image_id": r.get("image_id"), "answer": r.get("answer"),
                    "gold_raw": r.get("gold_raw")})
    return pools


def tool_to_datasets(pools):
    om = json.loads(ORACLE_MAP.read_text())
    inv = defaultdict(set)
    for cell, spec in om.items():
        if isinstance(spec, dict) and spec.get("tool"):
            ds = cell.split("::")[0]
            if ds in pools:
                inv[spec["tool"]].add(ds)
    return inv


def branch_of(sid, rec):
    ds = GATE_SPEC[sid][0]
    if ds == "AREDS_amd_severity_12class":
        idx = int(rec["gold_raw"])
        if idx <= 2:
            return "negative"
        return "late" if idx >= 9 else ("pre_late" if sid in ("D7", "D8", "D9") else "positive")
    return "negative" if str(rec["answer"]) in ("No", "absent") else "positive"


def gate_gold(sid, rec):
    ds = GATE_SPEC[sid][0]
    if ds == "AREDS_amd_severity_12class":
        idx = int(rec["gold_raw"])
        return {"amd_present": idx >= 3, "stage_idx": idx, "pre_late": 3 <= idx <= 8}
    key = {"CFP_DR": "dr_present", "OCT_AMD": "amd_present", "SLO_AMD": "amd_present"}[ds]
    return {key: str(rec["answer"]) in ("Yes", "present")}


_AREDS_PID = re.compile(r"^(\d+)_")
_AREDS_EYE = re.compile(r"_(LE|RE)(?:_|$)")


def cluster_of(dataset, rec, image_path):
    if dataset.startswith("AREDS"):
        iid = str(rec.get("image_id") or "")
        pid, eye = _AREDS_PID.match(iid), _AREDS_EYE.search(iid)
        if pid and eye:
            return f"AREDS_{pid.group(1)}_{eye.group(1)}", "eye"
    return image_path, "image"


def stage_candidates(args):
    scen = json.loads((HERE / "scenarios.json").read_text())
    pools = load_pools()
    inv = tool_to_datasets(pools)

    units = []
    for sid, s in scen.items():
        for br in s["branches"]:
            if br is None:
                dss = sorted(set().union(*[inv.get(t, set()) for t in s["anchor_chain"]])
                             or set())
                imgs = {p: ds for ds in dss for p in pools[ds]}
            else:
                ds = s["gate_dataset"]
                dss = [ds]
                imgs = {p: ds for p, r in pools[ds].items() if branch_of(sid, r) == br}
            units.append({"sid": sid, "branch": br, "datasets": dss, "images": imgs})

    units.sort(key=lambda u: len(u["images"]))
    rng = random.Random(SEED)
    used = set()
    picks = {(u["sid"], u["branch"]): [] for u in units}

    def take(u, n):
        avail = sorted(set(u["images"]) - used)
        by_ds = defaultdict(list)
        for p in avail:
            by_ds[u["images"][p]].append(p)
        for v in by_ds.values():
            rng.shuffle(v)
        picked, keys = [], sorted(by_ds)
        while len(picked) < min(n, len(avail)) and keys:
            k = keys[len(picked) % len(keys)]
            if not by_ds[k]:
                keys = [x for x in keys if by_ds[x]]
                continue
            picked.append(by_ds[k].pop())
        used.update(picked)
        picks[(u["sid"], u["branch"])].extend(picked)
        return len(picked)

    for u in units:
        got = take(u, PER_UNIT)
        if got < PER_UNIT:
            print(f"FATAL {u['sid']}/{u['branch']}: only {got} images available, need {PER_UNIT}")
            sys.exit(1)
    target = PER_UNIT * OVERSAMPLE
    while True:
        progressed = False
        for u in units:
            k = (u["sid"], u["branch"])
            if len(picks[k]) >= target:
                continue
            if take(u, min(50, target - len(picks[k]))):
                progressed = True
        if not progressed:
            break

    out, report = [], []
    for u in units:
        picked = picks[(u["sid"], u["branch"])]
        report.append((u["sid"], u["branch"], len(u["images"]), len(picked)))
        for rank, p in enumerate(picked):
            out.append({"scenario_id": u["sid"], "branch": u["branch"], "rank": rank,
                        "image_path": p, "source_dataset": u["images"][p]})

    with (HERE / "candidates.jsonl").open("w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    tight = [r for r in report if r[3] < PER_UNIT * 1.5]
    print(f"candidates.jsonl: {len(out)} candidate images over {len(units)} draw units "
          f"(oversample {OVERSAMPLE}x), {len(used)} distinct")
    print(f"units with < 1.5x oversample headroom: {len(tight)}")
    for sid, br, av, n in tight:
        print(f"   {sid}/{br}: {n} candidates from {av} available")


def stage_items(args):
    scen = json.loads((HERE / "scenarios.json").read_text())
    pools = load_pools()
    ds_owner = defaultdict(set)
    for tool, dss in tool_to_datasets(pools).items():
        for ds in dss:
            ds_owner[ds].add(tool)
    qs = defaultdict(list)
    for row in __import__("csv").DictReader(open(HERE / "orchestration_question_templates.csv")):
        qs[row["scenario_id"]].append(row)

    gate = {}
    gp = HERE / "gate_prepass.jsonl"
    if not args.no_gate:
        if not gp.exists():
            print("gate_prepass.jsonl missing — run run_gate_prepass.py first, "
                  "or pass --no-gate for a PROVISIONAL build")
            sys.exit(1)
        for line in gp.open():
            r = json.loads(line)
            gate[r["image_path"]] = r

    cands = defaultdict(list)
    for line in (HERE / "candidates.jsonl").open():
        r = json.loads(line)
        cands[(r["scenario_id"], r["branch"])].append(r)
    for v in cands.values():
        v.sort(key=lambda r: r["rank"])

    items, seq, cl_levels, dropped = [], defaultdict(int), defaultdict(set), 0
    for (sid, br), rows in sorted(cands.items()):
        s = scen[sid]
        kept = 0
        for r in rows:
            if kept >= PER_UNIT:
                break
            g = gate.get(r["image_path"])
            if not args.no_gate:
                if not g or g["detected_modality"] != s["modality"] or g["confidence"] < 0.5:
                    dropped += 1
                    continue
            rec = pools[r["source_dataset"]][r["image_path"]]
            cid, level = cluster_of(r["source_dataset"], rec, r["image_path"])
            cl_levels[r["source_dataset"]].add(level)

            required = [t["name"] for t in s["tools"] if not t["gate"]]
            gated = [t for t in s["tools"] if t["gate"]]
            fired = [t["name"] for t in gated if br and cond_holds(t["gate"], br)]
            forbidden = [t["name"] for t in gated if not (br and cond_holds(t["gate"], br))]
            q = qs[sid][kept % len(qs[sid])]
            seq[sid] += 1
            items.append({
                "item_id": f"{sid}_{q['template_id']}_{r['source_dataset']}_{seq[sid]:07d}",
                "scenario_id": sid, "category": s["category"], "template_id": q["template_id"],
                "question": q["question"],
                "image_path": r["image_path"], "image_id": rec["image_id"],
                "modality": s["modality"], "source_dataset": r["source_dataset"],
                "source_tool": next((t for t in s["anchor_chain"]
                                     if t in ds_owner.get(r["source_dataset"], set())),
                                    sorted(ds_owner.get(r["source_dataset"], {""}))[0] or None),
                "anchor_chain": s["anchor_chain"],
                "gate_pass": None if args.no_gate else
                             {"detected_modality": g["detected_modality"],
                              "detector_confidence": g["confidence"],
                              "quality_p_good": g.get("p_good")},
                "branch": br,
                "gate_gold": gate_gold(sid, rec) if br else None,
                "required_tools": sorted(set(required + fired)),
                "forbidden_tools": sorted(forbidden),
                "conditional_rule": [{"tool": t["name"], "gate_tool": s["anchor_chain"][
                                          max(0, s["anchor_chain"].index(t["name"]) - 1)],
                                      "condition": t["gate"]} for t in gated],
                "hard_order": [p for p in s["hard_order"]
                               if p[0] in set(required + fired) and p[1] in set(required + fired)],
                "soft_order": [p for p in s["soft_order"]
                               if p[0] in set(required + fired) and p[1] in set(required + fired)],
                "kb_required": s["kb_required"],
                "n_calls_expected": len(set(required + fired)),
                "clinical_gold": {"answer": rec["answer"], "gold_raw": rec["gold_raw"]},
                "dedup_unit": level, "cluster_id": cid,
                "split": "ID", "selected": 1})
            kept += 1
        if kept < PER_UNIT:
            print(f"FATAL {sid}/{br}: only {kept} items survived the gate, need {PER_UNIT}")
            sys.exit(1)

    name = "items_pregate.jsonl" if args.no_gate else "items.jsonl"
    with (HERE / name).open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")

    manifest = {
        "seed": SEED, "per_unit": PER_UNIT, "oversample": OVERSAMPLE,
        "provisional": bool(args.no_gate),
        "n_items": len(items), "n_units": len(cands),
        "n_distinct_images": len({i["image_path"] for i in items}),
        "gate_filtered_out": dropped,
        "cluster_level_by_dataset": {k: sorted(v) for k, v in sorted(cl_levels.items())},
        "per_scenario": {sid: n for sid, n in sorted(seq.items())},
    }
    (HERE / ("manifest_pregate.json" if args.no_gate else "manifest.json")).write_text(
        json.dumps(manifest, indent=2))
    print(f"{name}: {len(items)} items, {manifest['n_distinct_images']} distinct images, "
          f"{dropped} dropped by the gate")
    if args.no_gate:
        print("PROVISIONAL — gate_pass is null. Not the frozen benchmark.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spec")
    sub.add_parser("candidates")
    p = sub.add_parser("items")
    p.add_argument("--no-gate", action="store_true")
    a = ap.parse_args()
    {"spec": stage_spec, "candidates": stage_candidates, "items": stage_items}[a.cmd](a)
