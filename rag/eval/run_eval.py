from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from indexing import config as C
from indexing.retrieve import Retriever


def _load_gold() -> list[dict]:
    p = Path(__file__).resolve().parent / "gold_queries.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def _ranked_records(results: list[dict]) -> list[str]:
    seen, out = set(), []
    for r in results:
        if r["record_id"] not in seen:
            seen.add(r["record_id"]); out.append(r["record_id"])
    return out


def _metrics(per_query: list[tuple[list[str], list[str]]]) -> dict:
    def recall_at(k):
        return sum(any(e in ranked[:k] for e in exp) for ranked, exp in per_query) / len(per_query)
    mrr = 0.0
    ndcg = 0.0
    for ranked, exp in per_query:
        rr = next((1 / (i + 1) for i, rid in enumerate(ranked) if rid in exp), 0.0)
        mrr += rr
        rels = [1 if rid in exp else 0 for rid in ranked[:10]]
        dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(sum(rels), 10))) if any(rels) else 0
        ndcg += (dcg / idcg) if idcg else 0.0
    n = len(per_query)
    return {"recall@1": recall_at(1), "recall@5": recall_at(5), "recall@10": recall_at(10),
            "mrr": mrr / n, "ndcg@10": ndcg / n}


def _run_config(R, gold, *, mode, use_rerank, register_mode, k, use_register_intent) -> dict:
    pq, leak_num, leak_den = [], 0, 0
    per_type = {}
    for g in gold:
        intent = {"register": g["register"]} if (use_register_intent and g["register"]) else None
        res = R.rank(g["query"], intent=intent, mode=mode, use_rerank=use_rerank,
                     register_mode=register_mode, k=k, n=50)
        ranked = _ranked_records(res["results"])
        pq.append((ranked, g["expected_record_ids"]))
        per_type.setdefault(g["type"], []).append((ranked, g["expected_record_ids"]))
        if g["register"]:
            for r in res["results"][:10]:
                leak_den += 1
                if r["register"] != g["register"]:
                    leak_num += 1
    m = _metrics(pq)
    m["by_type_recall@10"] = {t: round(_metrics(v)["recall@10"], 3) for t, v in sorted(per_type.items())}
    m["xreg_leakage@10"] = round(leak_num / leak_den, 3) if leak_den else None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(C.STORE_PATH))
    ap.add_argument("--model", default=C.EMBED_MODEL)
    ap.add_argument("--dim", type=int, default=C.EMBED_DIM)
    a = ap.parse_args()

    gold = _load_gold()
    R = Retriever(store_path=Path(a.store), model=a.model, dim=a.dim)
    tag = Path(a.store).stem
    print(f"eval on store={a.store} model={a.model} | {len(gold)} gold queries\n")

    configs = [
        ("dense_only",        dict(mode="dense",  use_rerank=False, register_mode="boost", k=50, use_register_intent=False)),
        ("bm25_only",         dict(mode="bm25",   use_rerank=False, register_mode="boost", k=50, use_register_intent=False)),
        ("hybrid_norerank",   dict(mode="hybrid", use_rerank=False, register_mode="boost", k=50, use_register_intent=False)),
        ("hybrid_rerank",     dict(mode="hybrid", use_rerank=True,  register_mode="boost", k=50, use_register_intent=False)),
        ("hybrid_reg_boost",  dict(mode="hybrid", use_rerank=True,  register_mode="boost", k=50, use_register_intent=True)),
        ("hybrid_reg_demote", dict(mode="hybrid", use_rerank=True,  register_mode="demote", k=50, use_register_intent=True)),
        ("hybrid_reg_filter", dict(mode="hybrid", use_rerank=True,  register_mode="filter", k=50, use_register_intent=True)),
        ("hybrid_K20",        dict(mode="hybrid", use_rerank=True,  register_mode="boost", k=20, use_register_intent=False)),
        ("hybrid_K100",       dict(mode="hybrid", use_rerank=True,  register_mode="boost", k=100, use_register_intent=False)),
    ]
    results = {}
    hdr = f"{'config':20} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'MRR':>6} {'nDCG':>6} {'xreg_leak':>10}"
    print(hdr); print("-" * len(hdr))
    for name, cfg in configs:
        m = _run_config(R, gold, **cfg)
        results[name] = m
        print(f"{name:20} {m['recall@1']:6.3f} {m['recall@5']:6.3f} {m['recall@10']:6.3f} "
              f"{m['mrr']:6.3f} {m['ndcg@10']:6.3f} {str(m['xreg_leakage@10']):>10}")

    print("\nby-type recall@10 (hybrid_rerank):")
    for t, v in results["hybrid_rerank"]["by_type_recall@10"].items():
        print(f"   {t:16} {v}")

    out = C.REPO_ROOT / "eval"
    (out / f"metrics_{tag}.json").write_text(json.dumps(
        {"store": a.store, "model": a.model, "n_gold": len(gold), "configs": results}, indent=2))
    with open(out / f"per_query_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "type", "query", "register", "hit@10", "first_rank", "top_records"])
        for g in gold:
            res = R.rank(g["query"], mode="hybrid", use_rerank=True, k=50, n=50)
            ranked = _ranked_records(res["results"])
            hit = any(e in ranked[:10] for e in g["expected_record_ids"])
            fr = next((i + 1 for i, rid in enumerate(ranked) if rid in g["expected_record_ids"]), "")
            w.writerow([g["id"], g["type"], g["query"], g["register"], int(hit), fr, "|".join(ranked[:3])])
    print(f"\ndumped eval/metrics_{tag}.json + eval/per_query_{tag}.csv")


if __name__ == "__main__":
    main()
