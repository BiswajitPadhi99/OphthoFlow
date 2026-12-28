from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_NAME = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--root=")), "ID")
SPLIT_DIR = HERE / ROOT_NAME
QA = SPLIT_DIR / "QA_sets"
MAP = json.loads((SPLIT_DIR / "slot_fill_map.json").read_text())

_NUMERIC = re.compile(r"^-?\d+(?:\.\d+)?$")

ORD_ORDER = {}
for _e in MAP.values():
    if _e["style"] == "Ord":
        ORD_ORDER[(_e["content_type"], _e["dataset"])] = (
            _e.get("ord_label_space") or _e.get("label_space"))


def main() -> int:
    fails, seen_ids, n = Counter(), set(), 0
    examples, per_cell = {}, defaultdict(Counter)

    def fail(key, item):
        fails[key] += 1
        examples.setdefault(key, item)

    for d in sorted(QA.iterdir()):
        jl = d / "items.jsonl"
        if not jl.exists():
            fail("missing_items_jsonl", {"item_id": d.name})
            continue
        for line in open(jl):
            it = json.loads(line)
            n += 1
            st, ans, opts, q = it["style"], it["answer"], it["options"], it["question"]
            per_cell[d.name][st] += 1

            if it["item_id"] in seen_ids:
                fail("duplicate_item_id", it)
            seen_ids.add(it["item_id"])
            if re.search(r"\{\w+\}", q):
                fail("unsubstituted_slot", it)
            if not it.get("image_path"):
                fail("missing_image_path", it)
            if it.get("gold_raw") in (None, ""):
                fail("empty_gold_raw", it)

            if st == "Bin" and ans not in ("Yes", "No"):
                fail("bin_gold_not_yes_no", it)
            if st in ("MCQ", "Ord"):
                if not opts:
                    fail(f"{st}_missing_options", it)
                elif ans not in opts:
                    fail(f"{st}_gold_not_in_options", it)
            if st == "Multi":
                if not opts:
                    fail("multi_missing_options", it)
                elif not set(ans) <= set(opts):
                    fail("multi_positive_not_in_options", it)
            if st == "Short":
                space = it.get("label_space") or []
                if space and not _NUMERIC.match(str(ans).strip()) and ans not in space:
                    fail("short_gold_outside_label_space", it)
            if st == "Ord" and opts:
                want = ORD_ORDER.get((it["content_type"], d.name.split("_", 1)[1]))
                if want and opts != [o for o in want if o in opts]:
                    fail("ord_options_reordered", it)

            a = ans if isinstance(ans, str) else ""
            if len(a) > 3 and re.search(r"\b" + re.escape(a.lower()) + r"\b", q.lower()):
                fail("gold_in_stem", it)

    for d in sorted(QA.iterdir()):
        cf = d / "items.csv"
        if not cf.exists():
            fail("missing_items_csv", {"item_id": d.name})
            continue
        rows = list(csv.DictReader(open(cf, newline="")))
        if any(r["selected"] != "0" for r in rows):
            fail("selected_not_zero", {"item_id": d.name})
        if len(rows) != sum(per_cell[d.name].values()):
            fail("csv_jsonl_row_mismatch", {"item_id": d.name})

    print(f"cells: {len(per_cell)}   items validated: {n}")
    if not fails:
        print("\nPASS — every structural check holds.")
        return 0
    print(f"\nFAIL — {sum(fails.values())} problems in {len(fails)} categories:")
    for k, v in fails.most_common():
        print(f"  {k}: {v}")
        ex = examples.get(k, {})
        if ex.get("question"):
            print(f"      {ex['item_id']}\n      Q: {ex['question']}\n"
                  f"      A: {ex['answer']}  opts={ex.get('options')}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
