#!/usr/bin/env python3
from __future__ import annotations

import collections
import json
import math
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
ITEMS = EVAL.parents[0] / "v1_selected" / "items.jsonl"
DEFAULT_RUN = EVAL / "runs" / "v1_gpt53_full"

DROPPED = {
    ("progression", "Ord"): "time-course gold, not a risk question",
    ("progression", "Short"): "malformed gold 'will progress (N years)' outside its label space",
}

_PUNCT = re.compile(r"[^a-z0-9%\.\-]+")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_PURE_NUM = re.compile(r"-?\d+(?:\.\d+)?$")
_SPLIT = re.compile(r"[;,]")


def norm(s) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", str(s).lower())).strip()


def as_num(s):
    if s is None:
        return None
    m = _NUM.search(str(s))
    return float(m.group(0)) if m else None


def is_numeric_gold(gold) -> bool:
    return bool(_PURE_NUM.fullmatch(str(gold).strip()))


def to_set(v):
    if v is None:
        return set()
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
    if norm(s) == "none":
        return set()
    return {norm(p) for p in _SPLIT.split(s) if norm(p)}


def tol_for(gold_num):
    return 5.0 if abs(gold_num) > 3 else 0.05


def dataset_of(item_id, content_type, style):
    pre = f"{content_type}_{style}_"
    return re.sub(r"_\d+$", "", item_id[len(pre):]) if item_id.startswith(pre) else "?"


def score_item(it, r):
    style, gold = it["style"], it["answer"]
    if r.get("error"):
        return "error", False, "<unparseable>"
    p = r.get("parsed_answer")
    if p is None or not str(p).strip():
        return "no_answer", False, "<unparseable>"

    pn = norm(p)
    space = [norm(x) for x in (it.get("options") or it.get("label_space") or [])]

    if style == "Bin":
        if pn not in ("yes", "no"):
            return "off_space", False, "<unparseable>"
        return "ok", pn == norm(gold), pn

    if style in ("MCQ", "Ord"):
        if pn not in space:
            return "off_space", False, "<unparseable>"
        return "ok", pn == norm(gold), pn

    if style == "Multi":
        ps, gs = to_set(p), to_set(gold)
        if ps and not ps <= set(space):
            return "off_space", False, "<unparseable>"
        return "ok", ps == gs, ";".join(sorted(ps)) or "<empty>"

    if is_numeric_gold(gold):
        gv, pv = float(str(gold).strip()), as_num(p)
        if pv is None:
            return "off_space", False, "<unparseable>"
        return "ok", abs(pv - gv) <= tol_for(gv), str(pv)
    if pn not in space:
        return "off_space", False, "<unparseable>"
    return "ok", pn == norm(gold), pn


def load(run_dir=None, keep_dropped=False):
    run_dir = Path(run_dir or DEFAULT_RUN)
    items = {}
    for line in ITEMS.open():
        d = json.loads(line)
        items[d["item_id"]] = d
    rows = {}
    for line in (run_dir / "results.jsonl").open():
        d = json.loads(line)
        rows[d["item_id"]] = d
    recs, dropped = [], collections.Counter()
    for iid, r in rows.items():
        it = items.get(iid)
        if it is None:
            continue
        key = (it["content_type"], it["style"])
        if key in DROPPED and not keep_dropped:
            dropped[key] += 1
            continue
        status, hit, pred = score_item(it, r)
        recs.append(dict(
            item_id=iid, content_type=it["content_type"], style=it["style"],
            split=it["split"], dataset=dataset_of(iid, it["content_type"], it["style"]),
            gold=it["answer"], gold_norm=norm(it["answer"]), pred=pred,
            raw_pred=r.get("parsed_answer"), options=it.get("options"),
            label_space=it.get("label_space"), status=status, hit=hit,
            unparseable=status in ("no_answer", "off_space", "error"),
            numeric=it["style"] == "Short" and is_numeric_gold(it["answer"]),
            image_id=it.get("image_id"), image_path=it.get("image_path"),
            dedup_unit=it.get("dedup_unit"), modality=it.get("modality_resolved"),
            prompt_tokens=r.get("prompt_tokens") or 0,
            completion_tokens=r.get("completion_tokens") or 0,
            cached_tokens=r.get("cached_tokens") or 0,
            total_tokens=r.get("total_tokens") or 0,
            n_llm_calls=r.get("n_llm_calls") or 0, n_tool_calls=r.get("n_tool_calls") or 0,
            n_rag_calls=r.get("n_rag_calls") or 0, wall_s=r.get("wall_s") or 0.0,
            throttles=r.get("throttles") or 0,
        ))
    return recs, dropped, len(rows)


def accuracy(g):
    return sum(1 for r in g if r["hit"]) / len(g) if g else None


def majority(g):
    if not g:
        return None
    return max(collections.Counter(r["gold_norm"] for r in g).values()) / len(g)


def macro_f1(g):
    tp = collections.Counter()
    fp = collections.Counter()
    fn = collections.Counter()
    truth = set()
    for r in g:
        t, p = r["gold_norm"], r["pred"]
        truth.add(t)
        if t == p:
            tp[t] += 1
        else:
            fn[t] += 1
            fp[p] += 1
    if not truth:
        return None
    out = 0.0
    for L in truth:
        P = tp[L] / max(tp[L] + fp[L], 1)
        R = tp[L] / max(tp[L] + fn[L], 1)
        out += 2 * P * R / (P + R) if P + R else 0.0
    return out / len(truth)


def _scale_groups(g):
    out = collections.defaultdict(list)
    for r in g:
        if r.get("options"):
            out[tuple(norm(x) for x in r["options"])].append(r)
    return out


def qwk(g):
    tot = num_w = 0
    for order, grp in _scale_groups(g).items():
        idx = {L: i for i, L in enumerate(order)}
        pairs = [(idx.get(r["gold_norm"]), idx.get(r["pred"])) for r in grp]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        if len(pairs) < 2:
            continue
        k = len(order)
        O = [[0] * k for _ in range(k)]
        for a, b in pairs:
            O[a][b] += 1
        ht = collections.Counter(a for a, _ in pairs)
        hp = collections.Counter(b for _, b in pairs)
        n = len(pairs)
        nu = de = 0.0
        for i in range(k):
            for j in range(k):
                w = (i - j) ** 2 / (k - 1) ** 2 if k > 1 else 0
                nu += w * O[i][j]
                de += w * ht[i] * hp[j] / n
        if de:
            num_w += (1 - nu / de) * n
            tot += n
    return num_w / tot if tot else None


def off_by_one(g):
    hit = 0
    for order, grp in _scale_groups(g).items():
        idx = {L: i for i, L in enumerate(order)}
        for r in grp:
            a, b = idx.get(r["gold_norm"]), idx.get(r["pred"])
            if a is not None and b is not None and abs(a - b) <= 1:
                hit += 1
    return hit / len(g) if g else None


def n_scales(g):
    return len(_scale_groups(g))


def multi_prf(g):
    gs = [to_set(r["gold"]) for r in g]
    ps = [set() if r["pred"] == "<unparseable>" else
          (set() if r["pred"] == "<empty>" else set(r["pred"].split(";"))) for r in g]
    tp = sum(len(a & b) for a, b in zip(gs, ps))
    fp = sum(len(b - a) for a, b in zip(gs, ps))
    fn = sum(len(a - b) for a, b in zip(gs, ps))
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    f1 = 2 * P * R / (P + R) if P + R else 0.0
    jac = sum(len(a & b) / max(len(a | b), 1) for a, b in zip(gs, ps)) / len(g)
    labels = sorted({x for a in gs for x in a})
    ham = sum(len(a ^ b) for a, b in zip(gs, ps)) / (len(g) * max(len(labels), 1))
    fs = []
    for L in labels:
        tp_ = sum(1 for a, b in zip(gs, ps) if L in a and L in b)
        fp_ = sum(1 for a, b in zip(gs, ps) if L not in a and L in b)
        fn_ = sum(1 for a, b in zip(gs, ps) if L in a and L not in b)
        p_ = tp_ / max(tp_ + fp_, 1)
        r_ = tp_ / max(tp_ + fn_, 1)
        fs.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
    return dict(micro_p=P, micro_r=R, micro_f1=f1, jaccard=jac, hamming=ham,
                macro_f1=sum(fs) / len(fs) if fs else None, n_labels=len(labels))


def bin_stats(g):
    tp = sum(1 for r in g if r["gold_norm"] == "yes" and r["pred"] == "yes")
    tn = sum(1 for r in g if r["gold_norm"] == "no" and r["pred"] == "no")
    fp = sum(1 for r in g if r["gold_norm"] == "no" and r["pred"] == "yes")
    fn = sum(1 for r in g if r["gold_norm"] == "yes" and r["pred"] == "no")
    npos = sum(1 for r in g if r["gold_norm"] == "yes")
    nneg = sum(1 for r in g if r["gold_norm"] == "no")
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(sens=tp / npos if npos else None, spec=tn / nneg if nneg else None,
                mcc=(tp * tn - fp * fn) / d if d else None, npos=npos, nneg=nneg)


def numeric_stats(g):
    pairs = [(float(r["pred"]), float(r["gold"])) for r in g if r["status"] == "ok"]
    if not pairs:
        return None
    errs = [abs(p - t) for p, t in pairs]
    mae = sum(errs) / len(errs)
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    mt = sum(t for _, t in pairs) / len(pairs)
    sst = sum((t - mt) ** 2 for _, t in pairs)
    r2 = 1 - sum((p - t) ** 2 for p, t in pairs) / sst if sst else None
    within = sum(1 for r in g if r["hit"]) / len(g)
    return dict(mae=mae, rmse=rmse, r2=r2, within=within,
                coverage=len(pairs) / len(g), tol=tol_for(mt))


def core(recs):
    return [r for r in recs if r["style"] != "Short"]


def shorts(recs):
    return [r for r in recs if r["style"] == "Short"]


def cell_of(r):
    st = r["style"]
    if st == "Short":
        st = "Short-num" if r["numeric"] else "Short-cat"
    return (r["content_type"], st)


def cell_macro_f1(g):
    if not g:
        return None
    if all(r["numeric"] for r in g):
        return None
    if g[0]["style"] == "Multi":
        return multi_prf(g)["macro_f1"]
    return macro_f1(g)


def macro_f1_agg(g):
    cells = collections.defaultdict(list)
    for r in g:
        cells[cell_of(r)].append(r)
    vals = []
    for c in cells.values():
        v = cell_macro_f1(c)
        if v is not None:
            vals.append(v)
    return sum(vals) / len(vals) if vals else None


def cluster_key(r):
    if r.get("dedup_unit") in ("patient", "eye") and r.get("image_id"):
        return "u:" + str(r["image_id"])
    return "i:" + str(r.get("image_path") or r["item_id"])


def cluster_boot(g, fn, n_boot=400, seed=42):
    units = collections.defaultdict(list)
    for r in g:
        units[cluster_key(r)].append(r)
    keys = list(units)
    if len(keys) < 3:
        return None, None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        flat = []
        for _ in range(len(keys)):
            flat.extend(units[keys[rng.randrange(len(keys))]])
        v = fn(flat)
        if v is not None:
            vals.append(v)
    if len(vals) < 20:
        return None, None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def pct(v, w=6):
    return f"{v*100:>{w}.1f}%" if v is not None else f"{'—':>{w+1}}"


def ci(lo, hi):
    return f"[{lo*100:4.1f},{hi*100:5.1f}]" if lo is not None else "     —      "
