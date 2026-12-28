#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import age_bands as AB

HERE = Path(__file__).resolve().parent
ARMS = ["agent_gpt-5.3", "vlm_gpt-5.3", "blind_gpt53", "oracle_v4"]
MIN_N = 100
REF = {"sex": "female", "race": "white"}


def pct(k, n):
    return f"{100*k/n:.1f}%" if n else "—"


def rate(per, key):
    k, n = per.get(key, (0, 0))
    return 100 * k / n if n else None


def tally(recs, demo, keyfn):
    acc = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        d = demo.get(r["item_id"])
        if d is None:
            continue
        k = keyfn(r, d)
        if k is None:
            continue
        acc[k][0] += bool(r["hit"])
        acc[k][1] += 1
    return {k: tuple(v) for k, v in acc.items()}


def stratified_gap(recs, demo, attr, group, ref):
    per = tally(recs, demo,
                lambda r, d: None if d[attr] == "unknown"
                else (r["content_type"], d["demo_dataset"], d[attr]))
    strata = {(ct, cp) for ct, cp, g in per}
    num = den = 0.0
    kept = []
    for ct, cp in strata:
        a, b = per.get((ct, cp, group)), per.get((ct, cp, ref))
        if not a or not b or a[1] < MIN_N or b[1] < MIN_N:
            continue
        ra, rb = 100 * a[0] / a[1], 100 * b[0] / b[1]
        if (ra >= 99 and rb >= 99) or (ra <= 1 and rb <= 1):
            continue
        w = a[1] + b[1]
        num += w * (ra - rb)
        den += w
        kept.append((ct, cp, a[1], b[1], ra, rb))
    return (num / den, int(den), kept) if den else (None, 0, [])


def gold_mix_divergence(recs, demo, attr, group, ref):
    acc = collections.defaultdict(collections.Counter)
    for r in recs:
        d = demo.get(r["item_id"])
        if d is None or d[attr] not in (group, ref):
            continue
        acc[(r["content_type"], d["demo_dataset"], d[attr])][str(r["gold"]).strip().lower()] += 1
    num = den = 0.0
    worst = None
    for ct, cp in {(k[0], k[1]) for k in acc}:
        a, b = acc.get((ct, cp, group)), acc.get((ct, cp, ref))
        if not a or not b or sum(a.values()) < MIN_N or sum(b.values()) < MIN_N:
            continue
        top = [g for g, _ in (a + b).most_common(5)]
        def dist(c):
            t = sum(c.values())
            v = {g: c[g] / t for g in top}
            v["other"] = 1 - sum(v.values())
            return v
        da, db = dist(a), dist(b)
        tvd = 0.5 * sum(abs(da[g] - db[g]) for g in set(da) | set(db))
        w = sum(a.values()) + sum(b.values())
        num += w * tvd
        den += w
        if worst is None or tvd > worst[0]:
            worst = (tvd, f"{ct}/{cp}")
    return (num / den, worst) if den else (None, None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--age-bands", choices=AB.SCHEMES, default="decade",
                    help="decade (default) is finer and confounds less within a band, but splits "
                         "every stratum six ways so fewer clear the n>=100 bar")
    a = ap.parse_args()
    REF["age_band"] = AB.REFERENCE[a.age_bands]
    out = a.out or HERE / ("FAIRNESS_RESULTS.md" if a.age_bands == "decade"
                           else "FAIRNESS_RESULTS_broad.md")

    demo = {r["item_id"]: r for r in csv.DictReader((HERE / "v1_fairness_map.csv").open())}
    for r in demo.values():
        r["age_band"] = AB.band(r["age"], a.age_bands)

    ans = {}
    for arm in ARMS:
        f = HERE / "answers" / f"{arm}.jsonl"
        if f.exists():
            ans[arm] = [json.loads(l) for l in f.open()]

    L = ["# Fairness — subgroup results", "",
         "Accuracy by demographic group, per arm.", "",
         f"Groups under n={MIN_N} are marked `!`.", ""]

    L += ["## 0. Which comparisons this benchmark can support", "",
          "| attribute | comparison | strata | min group n | verdict |", "|---|---|--:|--:|---|"]
    verdicts = {}
    for attr in ("sex", "age_band", "race"):
        ref = REF[attr]
        for g in sorted({r[attr] for r in demo.values()} - {"unknown", ref},
                        key=AB.sort_key(a.age_bands) if attr == "age_band" else None):
            _, _, ks = stratified_gap(ans["agent_gpt-5.3"], demo, attr, g, ref)
            mg = sum(k[2] for k in ks)
            tvd, worst = gold_mix_divergence(ans["agent_gpt-5.3"], demo, attr, g, ref)
            if not ks:
                v = "no informative stratum"
            elif tvd is not None and tvd > 0.15:
                v = f"gold-mix TVD {tvd:.2f} (worst `{worst[1]}` {worst[0]:.2f})"
            elif len(ks) == 1 or mg < 300:
                v = f"{len(ks)} cell(s), {mg:,} items"
            else:
                v = f"evaluable (gold-mix TVD {tvd:.2f})"
            verdicts[(attr, g)] = v
            L.append(f"| {attr} | {g} vs {ref} | {len(ks)} | {mg:,} | {v} |")
    BT = chr(96)
    ct_band = collections.defaultdict(collections.Counter)
    for r in demo.values():
        ct_band[r["content_type"]][r["age_band"]] += 1
    zero = {ct: [b for b in AB.ORDER[a.age_bands] if c[b] == 0] for ct, c in ct_band.items()}
    zero = {ct: bs for ct, bs in zero.items() if bs}
    spans = {}
    for cp in {r["demo_dataset"] for r in demo.values()}:
        ages = [int(r["age"]) for r in demo.values()
                if r["demo_dataset"] == cp and str(r["age"]).strip().isdigit()]
        if ages:
            spans[cp] = (min(ages), max(ages))
    ok = [g for (at, g), v in verdicts.items()
          if at == "age_band" and v.startswith("evaluable")]
    ok.sort(key=AB.sort_key(a.age_bands))

    L += ["", "| content type | bands with zero items | corpus |", "|---|---|---|"]
    CAUSE = {"progression": "AREDS",
             "quality": "UK Biobank",
             "systemic": "UK Biobank"}
    for ct in sorted(zero):
        bands = ", ".join(BT + b + BT for b in zero[ct])
        L.append("| " + ct + " | " + bands + " | "
                 + CAUSE.get(ct, "—") + " |")
    L += ["", "Age spans: "
          + ", ".join(BT + cp + BT + " " + str(lo) + "-" + str(hi)
                      for cp, (lo, hi) in sorted(spans.items())
                      if cp in ("AREDS", "UKB_cfp", "UKB_oct")) + ".", "",
          "Adjacent age-band comparisons: " + (", ".join(BT + g + BT for g in ok) or "none") + ".", ""]

    L += ["## 1. Stratified gap — the case-mix-matched comparison", "",
          f"Each group is compared with the reference group inside a (content_type, corpus)",
          f"stratum where both have >= {MIN_N} items; within-stratum differences are averaged",
          "weighted by stratum size.", "",
          "`diff` is group minus reference, in accuracy points. `strata` is how many cells",
          "survived. Saturated strata (both groups at 100%, or both at 0%) are dropped.", ""]
    for attr, title in (("sex", "Sex"), ("age_band", "Age band"), ("race", "Race")):
        ref = REF[attr]
        groups = sorted({r[attr] for r in demo.values()} - {"unknown", ref},
                        key=AB.sort_key(a.age_bands) if attr == "age_band" else None)
        L += [f"### {title} (reference = `{ref}`)", "",
              "| arm | " + " | ".join(f"{g} diff (n · strata)" for g in groups) + " |",
              "|---|" + "---|" * len(groups)]
        for arm, recs in ans.items():
            cells = []
            for g in groups:
                d, n, ks = stratified_gap(recs, demo, attr, g, ref)
                cells.append("**no informative stratum**" if d is None
                             else f"**{d:+.1f}** ({n:,} · {len(ks)})")
            L.append(f"| {arm} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["### Where the surviving gap comes from", "",
          "| attribute | comparison | agent | oracle (tools) | agent - oracle |", "|---|---|--:|--:|--:|"]
    for attr in ("sex", "age_band", "race"):
        ref = REF[attr]
        for g in sorted({r[attr] for r in demo.values()} - {"unknown", ref},
                        key=AB.sort_key(a.age_bands) if attr == "age_band" else None):
            d, _, ks = stratified_gap(ans["agent_gpt-5.3"], demo, attr, g, ref)
            o, _, _ = stratified_gap(ans["oracle_v4"], demo, attr, g, ref)
            if d is None or o is None:
                L.append(f"| {attr} | {g} vs {ref} | — | — | — |")
            else:
                L.append(f"| {attr} | {g} vs {ref} | {d:+.1f} | {o:+.1f} | **{d-o:+.1f}** |")
    L.append("")

    L += ["## 2. Pooled accuracy", ""]
    for attr, title in (("sex", "Sex"), ("age_band", "Age band"), ("race", "Race")):
        groups = sorted({r[attr] for r in demo.values()} - {"unknown"},
                        key=AB.sort_key(a.age_bands) if attr == "age_band" else None)
        L += [f"### {title}", "",
              "| arm | n | " + " | ".join(groups) + " | pooled gap |",
              "|---|--:|" + "--:|" * len(groups) + "--:|"]
        for arm, recs in ans.items():
            per = tally(recs, demo, lambda r, d: d[attr])
            cells, vals = [], []
            for g in groups:
                k, n = per.get(g, (0, 0))
                cells.append(pct(k, n) + ("!" if 0 < n < MIN_N else ""))
                if n >= MIN_N:
                    vals.append(100 * k / n)
            gap = f"{max(vals)-min(vals):.1f}" if len(vals) > 1 else "—"
            L.append(f"| {arm} | {sum(v[1] for v in per.values()):,} | " + " | ".join(cells)
                     + f" | {gap} |")
        L.append("")

    L += ["### Item share by content type, per group", ""]
    for attr, title in (("race", "Race"), ("age_band", "Age band")):
        mix = collections.defaultdict(collections.Counter)
        for r in ans["agent_gpt-5.3"]:
            d = demo.get(r["item_id"])
            if d and d[attr] != "unknown":
                mix[d[attr]][r["content_type"]] += 1
        cts = sorted({c for m in mix.values() for c in m})
        gs = sorted(mix, key=AB.sort_key(a.age_bands) if attr == "age_band" else None)
        L += [f"**{title}**", "", "| group | " + " | ".join(cts) + " |",
              "|---|" + "--:|" * len(cts)]
        for g in gs:
            t = sum(mix[g].values())
            L.append(f"| {g} | " + " | ".join(f"{100*mix[g][c]/t:.1f}%" for c in cts) + " |")
        L.append("")

    L += ["## 3. Within-cell detail", "",
          "### Sex, by content type", "",
          "| arm | content type | female | male | diff (M-F) | n |", "|---|---|--:|--:|--:|--:|"]
    for arm, recs in ans.items():
        per = tally(recs, demo,
                    lambda r, d: None if d["sex"] == "unknown" else (r["content_type"], d["sex"]))
        for ct in sorted({k[0] for k in per}):
            f_, m_ = per.get((ct, "female"), (0, 0)), per.get((ct, "male"), (0, 0))
            if f_[1] < MIN_N or m_[1] < MIN_N:
                continue
            L.append(f"| {arm} | {ct} | {pct(*f_)} | {pct(*m_)} | "
                     f"{100*m_[0]/m_[1] - 100*f_[0]/f_[1]:+.1f} | {f_[1]+m_[1]:,} |")
    L += ["", "### Race, within corpus", "",
          "| arm | corpus | asian | black | white | max-min | n |", "|---|---|--:|--:|--:|--:|--:|"]
    for arm, recs in ans.items():
        per = tally(recs, demo,
                    lambda r, d: None if d["race"] == "unknown" else (d["demo_dataset"], d["race"]))
        for corpus in sorted({k[0] for k in per}):
            cells, vals, tot = [], [], 0
            for g in ("asian", "black", "white"):
                k, n = per.get((corpus, g), (0, 0))
                tot += n
                cells.append(pct(k, n) + ("!" if 0 < n < MIN_N else ""))
                if n >= MIN_N:
                    vals.append(100 * k / n)
            if len(vals) < 2:
                continue
            L.append(f"| {arm} | {corpus} | " + " | ".join(cells)
                     + f" | {max(vals)-min(vals):.1f} | {tot:,} |")
    L.append("")

    L += ["## 4. Unparseable rate by group", "",
          "Unparseable counts as wrong.", "",
          "| arm | attribute | " + " | ".join(["min group", "max group", "spread"]) + " |",
          "|---|---|---|---|--:|"]
    for arm, recs in ans.items():
        for attr in ("sex", "race", "age_band"):
            acc = collections.defaultdict(lambda: [0, 0])
            for r in recs:
                d = demo.get(r["item_id"])
                if d is None or d[attr] == "unknown":
                    continue
                acc[d[attr]][0] += bool(r["unparseable"])
                acc[d[attr]][1] += 1
            rs = {g: 100 * k / n for g, (k, n) in acc.items() if n >= MIN_N}
            if len(rs) < 2:
                continue
            lo, hi = min(rs, key=rs.get), max(rs, key=rs.get)
            if rs[hi] - rs[lo] < 0.05:
                L.append(f"| {arm} | {attr} | all groups {rs[lo]:.1f}% | — | 0.0 |")
            else:
                L.append(f"| {arm} | {attr} | {lo} {rs[lo]:.1f}% | {hi} {rs[hi]:.1f}% | "
                         f"{rs[hi]-rs[lo]:.1f} |")
    L.append("")

    L += ["## 5. Sensitivity — dropping inferred mBRSET sex", "",
          "| arm | female (all) | male (all) | female (documented only) | male (documented only) |",
          "|---|--:|--:|--:|--:|"]
    for arm, recs in ans.items():
        allp = tally(recs, demo, lambda r, d: None if d["sex"] == "unknown" else d["sex"])
        docp = tally(recs, demo, lambda r, d: None
                     if d["sex"] == "unknown" or d["sex_source"] == "inferred" else d["sex"])
        L.append(f"| {arm} | {pct(*allp.get('female',(0,0)))} | {pct(*allp.get('male',(0,0)))} | "
                 f"{pct(*docp.get('female',(0,0)))} | {pct(*docp.get('male',(0,0)))} |")

    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}  [age bands: {a.age_bands}]")
    for attr in ("sex", "age_band", "race"):
        ref = REF[attr]
        for g in sorted({r[attr] for r in demo.values()} - {"unknown", ref},
                        key=AB.sort_key(a.age_bands) if attr == "age_band" else None):
            d, n, ks = stratified_gap(ans["agent_gpt-5.3"], demo, attr, g, ref)
            o, _, _ = stratified_gap(ans["oracle_v4"], demo, attr, g, ref)
            print(f"  agent {attr:9s} {g:7s} vs {ref:7s}: "
                  + (f"{d:+5.1f} pp  (oracle {o:+5.1f})  n={n:,} strata={len(ks)}"
                     if d is not None else "no informative stratum"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
