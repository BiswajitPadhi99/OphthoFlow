#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def norm(x):
    return re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()


def is_answer(v):
    return v is not None and norm(v) not in ("", "none", "declined")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "STATISTICS.md"))
    args = ap.parse_args()
    files = sorted(OUT.glob("normalized_short_*.json"))
    if not files:
        raise SystemExit(f"no arm files in {OUT}")
    arms = {}
    for f in files:
        d = json.loads(f.read_text())
        arms[d["arm"]] = d
    judges = list(next(iter(arms.values()))["judges"])
    strong = next(iter(arms.values())).get("strong_judge")
    L = ["# Normalizer — statistics", "",
         f"{len(arms)} arms · judges: {', '.join(judges)} · strong judge: {strong}", ""]

    L += ["## 1. Resolution ladder", "",
          "Each Short item stops at the first step that resolves it. `no_answer` is an item the "
          "arm left blank — nothing to normalize. `unresolved` means the strong judge was not "
          "consulted (dry run) or also declined.", "",
          "| arm | Short | strict | prepass | unanimous | " + (strong or "strong") +
          " | no answer | resolved |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
    tot = collections.Counter()
    for a, d in sorted(arms.items()):
        c = collections.Counter(d["by_source"])
        res = sum(1 for r in d["items"].values() if is_answer(r.get("final")))
        for k, v in c.items():
            tot[k] += v
        tot["short"] += d["n_short"]; tot["resolved"] += res
        L.append(f"| {a} | {d['n_short']:,} | {c.get('strict',0):,} | {c.get('prepass',0):,} | "
                 f"{c.get('unanimous',0):,} | {c.get(strong,0):,} | {c.get('no_answer',0):,} | "
                 f"{res:,} ({res/max(d['n_short'],1):.0%}) |")
    L.append(f"| **all** | **{tot['short']:,}** | **{tot['strict']:,}** | **{tot['prepass']:,}** | "
             f"**{tot['unanimous']:,}** | **{tot[strong]:,}** | **{tot['no_answer']:,}** | "
             f"**{tot['resolved']:,}** |")

    L += ["", "### What the normalizer recovered", "",
          "Items that did NOT match strictly are the ones the normalizer exists for. This is the "
          "share of those it turned into a usable answer.", "",
          "| arm | needed normalizing | recovered | recovery rate |", "|---|--:|--:|--:|"]
    for a, d in sorted(arms.items()):
        need = [r for r in d["items"].values() if r["final_source"] != "strict"
                and r["final_source"] != "no_answer"]
        got = [r for r in need if is_answer(r.get("final"))]
        L.append(f"| {a} | {len(need):,} | {len(got):,} | "
                 f"{len(got)/max(len(need),1):.1%} |")

    why = collections.Counter()
    changed = same = 0
    for d in arms.values():
        for r in d["items"].values():
            w = r.get("escalated_because")
            if not w:
                continue
            why[w] += 1
            sa = r.get(strong)
            if sa is None:
                continue
            uj = {norm(r[j]) for j in judges if r.get(j) is not None}
            if len(uj) == 1 and norm(sa) == next(iter(uj)):
                same += 1
            else:
                changed += 1
    L += ["", "## 2. Escalation", "",
          "Why the strong judge was consulted (counted per ITEM, so a shared answer counts once "
          "per item it covers).", "", "| reason | items |", "|---|--:|"]
    for k, v in why.most_common():
        L.append(f"| `{k}` | {v:,} |")
    L += ["", f"Where the three judges were unanimous but escalated anyway, the strong judge "
              f"agreed with them {same:,} times and overrode them {changed:,} times."]

    L += ["", "## 3. Inter-rater agreement (open-weight judges)", "",
          "Computed over items that reached the judges. Reported separately by BASIS "
          "(Stage-1 translation, Stage-2 judgement).", ""]
    def agree_stats(pred):
        uni = maj = none_ = n = 0
        pair = collections.Counter(); pairn = collections.Counter()
        for d in arms.values():
            for r in d["items"].values():
                if not all(r.get(j) is not None for j in judges):
                    continue
                if not pred(r):
                    continue
                n += 1
                v = [norm(r[j]) for j in judges]
                top = collections.Counter(v).most_common(1)[0][1]
                uni += top == len(judges); maj += top == len(judges) - 1 and len(judges) > 2
                none_ += top == 1 and len(judges) > 2
                for x, y in itertools.combinations(judges, 2):
                    pairn[(x, y)] += 1
                    pair[(x, y)] += norm(r[x]) == norm(r[y])
        return n, uni, maj, none_, pair, pairn
    for label, pred in (("all judged items", lambda r: True),
                        ("BASIS = NORMALIZED", lambda r: r.get("basis") == "NORMALIZED"),
                        ("BASIS = JUDGED", lambda r: r.get("basis") == "JUDGED")):
        n, uni, maj, none_, pair, pairn = agree_stats(pred)
        if not n:
            continue
        L += [f"**{label}** — n = {n:,}", "",
              f"- unanimous: {uni:,} ({uni/n:.1%})",
              f"- majority only: {maj:,} ({maj/n:.1%})",
              f"- no majority: {none_:,} ({none_/n:.1%})", ""]
        L += ["| pair | agreement |", "|---|--:|"]
        for k in pairn:
            L.append(f"| {k[0]} vs {k[1]} | {pair[k]/max(pairn[k],1):.1%} |")
        L.append("")

    sided = collections.Counter(); tot_split = 0
    for d in arms.values():
        for r in d["items"].values():
            sa = r.get(strong)
            if sa is None or not all(r.get(j) is not None for j in judges):
                continue
            v = {j: norm(r[j]) for j in judges}
            if len(set(v.values())) == 1:
                continue
            tot_split += 1
            for j, val in v.items():
                if val == norm(sa):
                    sided[j] += 1
    if tot_split:
        L += ["## 4. On split decisions, who did the strong judge agree with?", "",
              f"Over {tot_split:,} items where the open-weight judges disagreed.",
              "", "| judge | sided with | share |", "|---|--:|--:|"]
        for j in judges:
            L.append(f"| {j} | {sided[j]:,} | {sided[j]/tot_split:.1%} |")
        L.append("")

    L += ["## 5. Strict vs assisted", "",
          "`strict` counts only steps 1-2 (literal match and the deterministic negation rule); "
          "`assisted` adds every judged resolution.", "",
          "| arm | strict | assisted | judged-only | of which BASIS=JUDGED |", "|---|--:|--:|--:|--:|"]
    for a, d in sorted(arms.items()):
        st = sum(1 for r in d["items"].values() if r["final_source"] in ("strict", "prepass"))
        asst = sum(1 for r in d["items"].values() if is_answer(r.get("final")))
        jb = sum(1 for r in d["items"].values()
                 if is_answer(r.get("final")) and r.get("basis") == "JUDGED")
        L.append(f"| {a} | {st:,} | {asst:,} | {asst-st:,} | {jb:,} |")

    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}")
    print(f"  arms {len(arms)}  Short {tot['short']:,}  resolved {tot['resolved']:,}")


if __name__ == "__main__":
    main()
