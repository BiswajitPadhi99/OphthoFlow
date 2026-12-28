#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import collections
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ITEMS = HERE.parents[1] / "v1_selected" / "items.jsonl"

from resolve import concept_in_question

_P = re.compile(r"[^a-z0-9]+")


def norm(s):
    return _P.sub(" ", str(s).lower()).strip()


def as_num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group(0)) if m else None


def to_set(v):
    if isinstance(v, (list, tuple, set)):
        return {norm(x) for x in v if norm(x)}
    s = str(v).strip()
    if s in ("[]", "", "NONE", "none", "None"):
        return set()
    if s.startswith("[") and s.endswith("]"):
        try:
            return {norm(x) for x in json.loads(s.replace("'", '"')) if norm(x)}
        except Exception:
            pass
    return {norm(p) for p in s.split(",") if norm(p)}


def concept(content_type, gold):
    n = norm(gold)
    if content_type == "progression" and n.startswith("no progression"):
        return "no progression"
    return n


def hit_of(style, pred, gold):
    if pred is None:
        return False
    if style == "Multi":
        return to_set(pred) == to_set(gold)
    if isinstance(pred, (int, float)) and not isinstance(pred, bool):
        g = as_num(gold)
        return g is not None and abs(pred - g) <= (5.0 if abs(g) > 3 else 0.05)
    return norm(pred) == norm(gold)


def auroc(pairs):
    pos = [s for s, y in pairs if y]
    neg = [s for s, y in pairs if not y]
    if not pos or not neg:
        return None
    neg.sort()
    w = 0.0
    for s in pos:
        lo = bisect.bisect_left(neg, s)
        w += lo + 0.5 * (bisect.bisect_right(neg, s) - lo)
    return w / (len(pos) * len(neg))


def macro_f1(pairs):
    labs = sorted({t for t, _ in pairs})
    if not labs:
        return None
    fs = []
    for L in labs:
        tp = sum(1 for t, p in pairs if t == L and p == L)
        fp = sum(1 for t, p in pairs if t != L and p == L)
        fn = sum(1 for t, p in pairs if t == L and p != L)
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        fs.append(2 * P * R / P_R if (P_R := P + R) else 0.0)
    return sum(fs) / len(fs)


def qwk(pairs, order):
    idx = {L: i for i, L in enumerate(order)}
    p = [(idx.get(t), idx.get(pr)) for t, pr in pairs]
    p = [(a, b) for a, b in p if a is not None and b is not None]
    if len(p) < 2:
        return None
    k = len(order)
    O = [[0] * k for _ in range(k)]
    for a, b in p:
        O[a][b] += 1
    ht = collections.Counter(a for a, _ in p)
    hp = collections.Counter(b for _, b in p)
    n = len(p)
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2 if k > 1 else 0
            num += w * O[i][j]
            den += w * ht[i] * hp[j] / n
    return 1 - num / den if den else None


def mcc(pairs):
    tp = sum(1 for t, p in pairs if t == "yes" and p == "yes")
    tn = sum(1 for t, p in pairs if t == "no" and p == "no")
    fp = sum(1 for t, p in pairs if t == "no" and p == "yes")
    fn = sum(1 for t, p in pairs if t == "yes" and p == "no")
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else None


def cluster_boot(units, fn, n_boot, seed=42):
    keys = list(units)
    if len(keys) < 3:
        return None, None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        pick = [units[keys[rng.randrange(len(keys))]] for _ in range(len(keys))]
        flat = [x for g in pick for x in g]
        v = fn(flat)
        if v is not None:
            vals.append(v)
    if len(vals) < 20:
        return None, None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def ci_str(lo, hi):
    return f"[{lo*100:5.1f},{hi*100:5.1f}]" if lo is not None else "     —      "


def metrics_section(ok, items, run, n_boot):
    print(f"\n\n\nFULL METRICS — {run.name}   {len(ok):,} scored items")
    print(f"cluster bootstrap over patient/eye/image, {n_boot} resamples, 95% CI\n")
    def cluster_key(r):
        it = r["_it"]
        if it.get("dedup_unit") in ("patient", "eye") and it.get("image_id"):
            return f"u:{it['image_id']}"
        return f"i:{it.get('image_path') or r['item_id']}"

    def units_of(g):
        u = collections.defaultdict(list)
        for r in g:
            u[cluster_key(r)].append(r)
        return u

    def emit_numeric(ct, style, rows):
        pairs = [(r.get("pred"), as_num(r.get("gold"))) for r in rows]
        pairs = [(p, t) for p, t in pairs
                 if isinstance(p, (int, float)) and not isinstance(p, bool) and t is not None]
        if not pairs:
            print(f"  {ct:22}{'Short/n':7}{len(rows):>6,}{'MAE':>12}{'—':>8} {'':>13}"
                  f"{'no numeric predictions':>10}")
            return
        errs = [abs(p - t) for p, t in pairs]
        mae = sum(errs) / len(errs)
        rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
        mt = sum(t for _, t in pairs) / len(pairs)
        ss_t = sum((t - mt) ** 2 for _, t in pairs)
        r2 = 1 - sum((p - t) ** 2 for p, t in pairs) / ss_t if ss_t else None
        tol = 5.0 if mt > 3 else 0.05
        within = sum(1 for e in errs if e <= tol) / len(errs)
        cov = len(pairs) / len(rows)
        print(f"  {ct:22}{'Short/n':7}{len(rows):>6,}{'MAE':>12}{mae:>8.2f} {'':>13}"
              f"{'RMSE ' + format(rmse, '.2f'):>10}")
        print(f"  {'':22}{'':7}{'':>6}{'R2':>12}{(r2 if r2 else 0):>8.3f} {'':>13}"
              f"{'within±' + str(tol) + ' ' + format(within * 100, '.1f') + '%':>10}")
        if cov < 0.999:
            print(f"  {'':22}{'':7}{'':>6}{'answered':>12}{cov * 100:>7.1f}%")

    groups = collections.defaultdict(list)
    for r in ok:
        groups[(r["content_type"], r["style"])].append(r)

    print(f"  {'content type':22}{'style':7}{'n':>6}{'metric':>12}{'value':>9}{'95% CI':>14}"
          f"{'majority':>10}")
    print("  " + "-" * 82)
    for (ct, style) in sorted(groups):
        g_all = groups[(ct, style)]
        if style == "Short":
            num_rows = [r for r in g_all if as_num(r.get("gold")) is not None]
            g = [r for r in g_all if as_num(r.get("gold")) is None]
        else:
            num_rows, g = [], g_all

        if num_rows:
            emit_numeric(ct, style, num_rows)
        if not g:
            continue

        u = units_of(g)
        maj = max(collections.Counter(concept(ct, r.get("gold")) for r in g).values()) / len(g)

        style_label = "Short/c" if num_rows else style

        def emit(name, fn, show_maj=True):
            v = fn(g)
            if v is None:
                return
            lo, hi = cluster_boot(u, fn, n_boot)
            m = f"{maj*100:>9.1f}%" if show_maj else "       "
            print(f"  {ct:22}{style_label:7}{len(g):>6,}{name:>12}{v*100:>8.1f}%"
                  f"{ci_str(lo,hi):>14}{m}")

        if style == "Multi":
            def _exact(h):
                return sum(1 for r in h if to_set(r.get("pred")) == to_set(r.get("gold"))) / len(h)

            def _microf1(h):
                gs = [to_set(r.get("gold")) for r in h]
                ps = [to_set(r.get("pred")) for r in h]
                tp = sum(len(a & b) for a, b in zip(gs, ps))
                fp = sum(len(b - a) for a, b in zip(gs, ps))
                fn_ = sum(len(a - b) for a, b in zip(gs, ps))
                P = tp / max(tp + fp, 1)
                R = tp / max(tp + fn_, 1)
                return 2 * P * R / (P + R) if P + R else 0.0
            emit("exact-set", _exact)
            emit("micro-F1", _microf1, show_maj=False)
            continue

        def _acc(h):
            return sum(1 for r in h
                       if norm(r.get("pred")) == norm(r.get("gold"))) / len(h)

        def _mf1(h):
            return macro_f1([(norm(r.get("gold")), norm(r.get("pred"))) for r in h])
        emit("accuracy", _acc)
        emit("macro-F1", _mf1, show_maj=False)

        if style == "Ord":
            order = None
            for r in g:
                o = r["_it"].get("options")
                if o:
                    order = [norm(x) for x in o]
                    break
            if order:
                def _q(h, order=order):
                    return qwk([(norm(r.get("gold")), norm(r.get("pred"))) for r in h], order)
                emit("QWK", _q, show_maj=False)

        if style == "Bin":
            def _sens(h):
                p = [(norm(r.get("gold")), norm(r.get("pred"))) for r in h]
                d = sum(1 for t, _ in p if t == "yes")
                return sum(1 for t, q in p if t == "yes" and q == "yes") / d if d else None

            def _spec(h):
                p = [(norm(r.get("gold")), norm(r.get("pred"))) for r in h]
                d = sum(1 for t, _ in p if t == "no")
                return sum(1 for t, q in p if t == "no" and q == "no") / d if d else None

            def _mcc(h):
                return mcc([(norm(r.get("gold")), norm(r.get("pred"))) for r in h])
            emit("sensitivity", _sens, show_maj=False)
            emit("specificity", _spec, show_maj=False)
            emit("MCC", _mcc, show_maj=False)

    print("\n\n  THRESHOLD-FREE (raw model score, no operating point)")
    print("  " + "-" * 82)
    surv = [r for r in ok if (r.get("raw") or {}).get("risk_score") is not None]
    for style in ("Bin", "Short"):
        g = [r for r in surv if r["style"] == style]
        if not g:
            continue
        if style == "Bin":
            pr = [(r["raw"]["risk_score"], norm(r.get("gold")) == "yes") for r in g]
        else:
            pr = [(r["raw"]["risk_score"], not norm(r.get("gold")).startswith("will not"))
                  for r in g]
        a = auroc(pr)
        u = units_of(g)

        def _a(h, style=style):
            if style == "Bin":
                q = [(r["raw"]["risk_score"], norm(r.get("gold")) == "yes") for r in h]
            else:
                q = [(r["raw"]["risk_score"], not norm(r.get("gold")).startswith("will not"))
                     for r in h]
            return auroc(q)
        lo, hi = cluster_boot(u, _a, n_boot)
        print(f"  {'progression':22}{style:7}{len(g):>6,}{'AUROC':>12}{a*100:>8.1f}%"
              f"{ci_str(lo,hi):>14}")

    bins = [r for r in ok if r["style"] == "Bin" and (r.get("raw") or {}).get("probs")
            and len(r["raw"]["probs"]) == 2]
    byct = collections.defaultdict(list)
    for r in bins:
        labs = r["raw"].get("labels") or []
        asked = concept_in_question(r["_it"].get("question", ""), labs)
        if asked is None or asked not in labs:
            continue
        i = labs.index(asked)
        byct[r["content_type"]].append((r["raw"]["probs"][i], norm(r.get("gold")) == "yes", r))
    for ct, trip in sorted(byct.items()):
        a = auroc([(s, y) for s, y, _ in trip])
        if a is None:
            continue
        u = collections.defaultdict(list)
        for s, y, r in trip:
            u[cluster_key(r)].append((s, y))
        lo, hi = cluster_boot(u, lambda h: auroc(h), n_boot)
        print(f"  {ct:22}{'Bin':7}{len(trip):>6,}{'AUROC':>12}{a*100:>8.1f}%{ci_str(lo,hi):>14}")


def compare_section(rows_b, other, run_b):
    other = Path(other) if Path(other).is_absolute() else HERE / other
    a = {}
    for line in (other / "results.jsonl").open():
        try:
            r = json.loads(line)
        except Exception:
            continue
        a[r["item_id"]] = r
    b = {r["item_id"]: r for r in rows_b}
    shared = sorted(set(a) & set(b))
    print(f"\n\n  COMPARE — {other.name} (before) vs {run_b.name} (after), "
          f"{len(shared):,} shared rows")
    print("  " + "-" * 72)
    print(f"  {'cell':32}{'n':>7}{'before':>9}{'after':>9}{'delta':>9}")

    agg = collections.defaultdict(lambda: [0, 0, 0])
    for k in shared:
        cell = (b[k]["content_type"], b[k]["style"])
        agg[cell][0] += 1
        agg[cell][1] += hit_of(a[k]["style"], a[k].get("pred"), a[k].get("gold"))
        agg[cell][2] += hit_of(b[k]["style"], b[k].get("pred"), b[k].get("gold"))
    tot = [0, 0, 0]
    for cell, (n, oa, ob) in sorted(agg.items()):
        tot = [tot[0] + n, tot[1] + oa, tot[2] + ob]
        flag = "   <-" if oa != ob else ""
        print(f"  {cell[0] + '/' + cell[1]:32}{n:>7,}{100 * oa / n:>8.1f}%{100 * ob / n:>8.1f}%"
              f"{100 * (ob - oa) / n:>+8.1f}pp{flag}")
    print(f"  {'OVERALL':32}{tot[0]:>7,}{100 * tot[1] / tot[0]:>8.1f}%"
          f"{100 * tot[2] / tot[0]:>8.1f}%{100 * (tot[2] - tot[1]) / tot[0]:>+8.1f}pp")
    sa = collections.Counter(r.get("status") for r in a.values())
    sb = collections.Counter(r.get("status") for r in b.values())
    print(f"\n  status before: {dict(sa)}\n  status after : {dict(sb)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default=str(HERE / "runs" / "oracle_v3"))
    ap.add_argument("--boot", type=int, default=400,
                    help="cluster-bootstrap resamples for the metrics section")
    ap.add_argument("--ceiling-only", action="store_true",
                    help="skip the metrics section (it is the slow half)")
    ap.add_argument("--compare", metavar="RUN_DIR",
                    help="also print a cell-by-cell before/after against this run. Both sides "
                         "are scored with THIS file's hit_of().")
    args = ap.parse_args()
    run = Path(args.run_dir) if Path(args.run_dir).is_absolute() else HERE / args.run_dir
    res = run / "results.jsonl"
    if not res.exists():
        sys.exit(f"no results at {res}")
    rows = {}
    for line in res.open():
        try:
            r = json.loads(line)
        except Exception:
            continue
        rows[r["item_id"]] = r
    rows = list(rows.values())
    items = {r["item_id"]: r for r in (json.loads(l) for l in ITEMS.open())}
    print(f"TOOL-ORACLE — {run.name}   {len(rows):,} items scored\n")

    st = collections.Counter(r.get("status") for r in rows)
    print("  status: " + "  ".join(f"{k}={v:,}" for k, v in st.most_common()))

    ok = [r for r in rows if r.get("status") == "ok"]
    buckets = collections.defaultdict(list)
    for r in ok:
        buckets[r["content_type"]].append(r)

    print(f"\n  {'content type':24}{'n':>7}{'acc':>9}{'majority':>11}{'lift':>10}")
    print("  " + "-" * 62)
    tot_h = tot_n = 0
    for ct in sorted(buckets):
        g = buckets[ct]
        h = sum(1 for r in g if hit_of(r["style"], r.get("pred"), r.get("gold")))
        cc = collections.Counter(concept(ct, r.get("gold")) for r in g)
        maj = max(cc.values()) / len(g)
        tot_h += h
        tot_n += len(g)
        print(f"  {ct:24}{len(g):>7,}{h/len(g)*100:>8.1f}%{maj*100:>10.1f}%"
              f"{h/len(g)*100 - maj*100:>+9.1f}pp")
    if tot_n:
        print("  " + "-" * 62)
        print(f"  {'OVERALL':24}{tot_n:>7,}{tot_h/tot_n*100:>8.1f}%")

    pr = [r for r in ok if r["content_type"] == "progression"
          and (r.get("raw") or {}).get("risk_score") is not None]
    if pr:
        print("\n\n  PROGRESSION — scored from the RAW HAZARD SCORE (threshold-free)")
        print("  " + "-" * 62)
        b = [r for r in pr if r["style"] == "Bin"]
        if b:
            a = auroc([(r["raw"]["risk_score"], norm(r["gold"]) == "yes") for r in b])
            print(f"  Bin      AUROC {a:.3f}   (n={len(b):,}, "
                  f"pos={sum(1 for r in b if norm(r['gold'])=='yes'):,})")
        sh = [r for r in pr if r["style"] == "Short"]
        if sh:
            prog = [(r["raw"]["risk_score"], not norm(r["gold"]).startswith("will not"))
                    for r in sh]
            a = auroc(prog)
            wh = sum(1 for r in sh if (not norm(r.get("pred", "")).startswith("will not"))
                     == (not norm(r["gold"]).startswith("will not")))
            tp = [r for r in sh if not norm(r["gold"]).startswith("will not")]
            yr = sum(1 for r in tp if norm(r.get("pred")) == norm(r["gold"]))
            print(f"  Short    AUROC {a:.3f}   WHETHER {wh/len(sh)*100:.1f}%   "
                  f"WHEN {yr/max(len(tp),1)*100:.1f}% (n={len(tp)})")
        for style in ("Ord", "MCQ"):
            g = [r for r in pr if r["style"] == style]
            if not g:
                continue
            named = sum(1 for r in g
                        if not norm(r.get("pred", "")).startswith(("no progression", "outside")))
            print(f"  {style:8} predictions naming a time/tail: {named:,} of {len(g):,}"
                  f"{'   <-- CONSTANT PREDICTOR' if named == 0 else ''}")

    mu = [r for r in ok if r["style"] == "Multi"]
    if mu:
        gs = [to_set(r.get("gold")) for r in mu]
        ps = [to_set(r.get("pred")) for r in mu]
        tp = sum(len(g & p) for g, p in zip(gs, ps))
        fp = sum(len(p - g) for g, p in zip(gs, ps))
        fn = sum(len(g - p) for g, p in zip(gs, ps))
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        empty = sum(1 for g in gs if not g) / len(gs)
        print("\n\n  MULTI-LABEL")
        print("  " + "-" * 62)
        print(f"  exact-set {sum(1 for g,p in zip(gs,ps) if g==p)/len(mu)*100:.1f}%   "
              f"'always empty' baseline {empty*100:.1f}%")
        print(f"  micro-P {P:.3f}  micro-R {R:.3f}  micro-F1 {2*P*R/max(P+R,1e-9):.3f}")
        print(f"  gold mean |set| {sum(len(g) for g in gs)/len(gs):.2f}   "
              f"pred mean |set| {sum(len(p) for p in ps)/len(ps):.2f}")

    print(f"\n\n  {'style':10}{'n':>7}{'acc':>9}{'majority':>11}{'lift':>10}")
    print("  " + "-" * 48)
    for style in ("Bin", "MCQ", "Ord", "Multi", "Short"):
        g = [r for r in ok if r["style"] == style]
        if not g:
            continue
        h = sum(1 for r in g if hit_of(style, r.get("pred"), r.get("gold")))
        cc = collections.Counter(concept(r["content_type"], r.get("gold")) for r in g)
        maj = max(cc.values()) / len(g)
        print(f"  {style:10}{len(g):>7,}{h/len(g)*100:>8.1f}%{maj*100:>10.1f}%"
              f"{h/len(g)*100 - maj*100:>+9.1f}pp")

    print(f"\n\n  {'split':10}{'n':>7}{'acc':>9}")
    print("  " + "-" * 28)
    for sp in ("ID", "OOD"):
        g = [r for r in ok if items.get(r["item_id"], {}).get("split") == sp]
        if not g:
            continue
        h = sum(1 for r in g if hit_of(r["style"], r.get("pred"), r.get("gold")))
        print(f"  {sp:10}{len(g):>7,}{h/len(g)*100:>8.1f}%")

    if args.compare:
        compare_section(rows, args.compare, run)

    if not args.ceiling_only:
        for r in ok:
            r["_it"] = items.get(r["item_id"], {})
        metrics_section(ok, items, run, args.boot)


if __name__ == "__main__":
    main()
