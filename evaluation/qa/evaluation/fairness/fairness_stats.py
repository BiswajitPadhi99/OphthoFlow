#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

import age_bands as AB

HERE = Path(__file__).resolve().parent
MIN_N = 100


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--age-bands", choices=AB.SCHEMES, default="decade")
    a = ap.parse_args()
    out = a.out or HERE / ("FAIRNESS_COMPOSITION.md" if a.age_bands == "decade"
                           else "FAIRNESS_COMPOSITION_broad.md")

    rows = list(csv.DictReader((HERE / "v1_fairness_map.csv").open()))
    for r in rows:
        r["age_band"] = AB.band(r["age"], a.age_bands)

    L = ["# Fairness — what is measurable", "",
         f"**{len(rows):,}** of 25,000 benchmark items carry a demographic "
         f"({len(rows)/25000:.1%}).", "",
         f"`OK` = at least {MIN_N} items in that group within that cell.", ""]

    for attr, title in (("sex", "Sex"), ("race", "Race"), ("age_band", "Age band")):
        c = collections.Counter(r[attr] for r in rows)
        L += [f"## {title} — overall", "", "| group | items | share |", "|---|--:|--:|"]
        for g, n in c.most_common():
            L.append(f"| {g} | {n:,} | {n/len(rows):.1%} |")
        L.append("")

    for attr, title in (("sex", "Sex"), ("race", "Race"), ("age_band", "Age band")):
        groups = [g for g in sorted({r[attr] for r in rows},
                                    key=AB.sort_key(a.age_bands) if attr == "age_band" else None)
                  if g != "unknown"]
        L += [f"## {title} — items per (content type, style)", "",
              "| content type | style | " + " | ".join(groups) + " | smallest | verdict |",
              "|---|---|" + "--:|" * (len(groups) + 1) + "---|"]
        cells = collections.defaultdict(collections.Counter)
        for r in rows:
            cells[(r["content_type"], r["style"])][r[attr]] += 1
        for (ct, st), c in sorted(cells.items()):
            vals = [c.get(g, 0) for g in groups]
            small = min(vals) if vals else 0
            verdict = "OK" if small >= MIN_N else ("thin" if small >= 30 else "**too small**")
            L.append(f"| {ct} | {st} | " + " | ".join(f"{v:,}" for v in vals)
                     + f" | {small:,} | {verdict} |")
        L.append("")

    L += ["## Source corpora behind the mapped items", "",
          "| corpus | items | sex known | race known |", "|---|--:|--:|--:|"]
    for d, n in collections.Counter(r["demo_dataset"] for r in rows).most_common():
        sub = [r for r in rows if r["demo_dataset"] == d]
        L.append(f"| {d} | {n:,} | {sum(1 for r in sub if r['sex']!='unknown'):,} | "
                 f"{sum(1 for r in sub if r['race']!='unknown'):,} |")

    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}  [age bands: {a.age_bands}]")
    for attr in ("sex", "race", "age_band"):
        c = collections.Counter(r[attr] for r in rows)
        ks = sorted(c, key=AB.sort_key(a.age_bands)) if attr == "age_band" \
            else [g for g, _ in c.most_common()]
        print(f"  {attr:9s} " + " · ".join(f"{g} {c[g]:,}" for g in ks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
