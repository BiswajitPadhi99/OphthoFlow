#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
KEY = "final_normalized_answer"


def apply_one(nf: Path, dry: bool) -> dict:
    d = json.loads(nf.read_text())
    arm, run = d["arm"], Path(d["source_run"])
    items = d["items"]
    res = run / "results.jsonl"
    if not res.exists():
        return {"arm": arm, "status": f"MISSING {res}"}

    tmp = res.with_suffix(".jsonl.tmp")
    stamped, ids, changed = 0, set(), 0
    sink = open(tmp, "w") if not dry else None
    try:
        for line in res.open():
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                if sink:
                    sink.write(line + "\n")
                continue
            iid = r.get("item_id")
            if iid in items:
                val = items[iid].get("final")
                if r.get(KEY, "\0") != val:
                    changed += 1
                r[KEY] = val
                stamped += 1
                ids.add(iid)
            if sink:
                sink.write(json.dumps(r, ensure_ascii=False) + "\n")
    finally:
        if sink:
            sink.close()

    st = {"arm": arm, "run": str(run), "rows_stamped": stamped, "ids_stamped": len(ids),
          "norm_items": len(items), "uncovered": len(set(items) - ids), "changed": changed,
          "null_final": sum(1 for i in ids if items[i].get("final") is None)}

    if not dry:
        bak = res.with_suffix(".jsonl.bak_prenorm")
        if not bak.exists():
            shutil.copy2(res, bak)
        tmp.replace(res)
        back = 0
        for line in res.open():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("item_id") in items and KEY in r:
                back += 1
        st["verified_on_disk"] = back
        st["ok"] = back == stamped
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = sorted(OUT.glob("normalized_short_*.json"))
    if not files:
        raise SystemExit(f"no normalizer output in {OUT}")

    print(f"{'arm':24} {'rows':>7} {'ids':>7} {'norm':>7} {'uncov':>6} {'chg':>7} {'null':>6}  ok")
    bad = 0
    for nf in files:
        s = apply_one(nf, a.dry_run)
        if "status" in s:
            print(f"{s['arm']:24} {s['status']}")
            bad += 1
            continue
        ok = "-" if a.dry_run else ("OK" if s["ok"] else "FAIL")
        if ok == "FAIL" or s["uncovered"]:
            bad += 1
        print(f"{s['arm']:24} {s['rows_stamped']:>7,} {s['ids_stamped']:>7,} {s['norm_items']:>7,} "
              f"{s['uncovered']:>6} {s['changed']:>7,} {s['null_final']:>6,}  {ok}")

    print(f"\n{len(files)} arms, key={KEY}" + ("  [DRY RUN — nothing written]" if a.dry_run else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
