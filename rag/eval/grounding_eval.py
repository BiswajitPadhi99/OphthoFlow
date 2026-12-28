from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import httpx

from indexing.retrieve import Retriever
from indexing import config as C

_OUT = Path(__file__).resolve().parent / "grounding_results.jsonl"
_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")


def _chat(messages: list[dict], temperature=0.0, max_tokens=400) -> str:
    key = os.environ["AZURE_OPENAI_API_KEY"]
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
    deploy = os.environ["AZURE_OPENAI_DEPLOYMENT"]
    url = f"{endpoint}/openai/deployments/{deploy}/chat/completions?api-version={_API_VERSION}"
    for attempt in range(5):
        try:
            r = httpx.post(url, headers={"api-key": key, "Content-Type": "application/json"},
                           json={"messages": messages, "temperature": temperature,
                                 "max_tokens": max_tokens}, timeout=90)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == 4:
                raise
            import time; time.sleep(2 ** attempt)


def _context(results: list[dict], records: list[dict], n=6) -> str:
    blocks = []
    for rec in records[:2]:
        sf = rec.get("structured_fields") or {}
        if sf:
            blocks.append(f"[{rec['name']}] structured: {json.dumps(sf, ensure_ascii=False)[:400]}")
    for r in results[:n]:
        blocks.append(f"[{r['name']} · {r['section_heading']} · {r['source_url']}]\n{r['text'][:700]}")
    return "\n\n".join(blocks)


_ANSWER_SYS = ("You are an ophthalmology assistant. Answer the question using ONLY the provided "
               "context. Cite source URLs in brackets. If the context is empty or irrelevant, say "
               "you do not have enough grounded information.")
_JUDGE_SYS = ("You are a strict grader. Given a QUESTION, CONTEXT, and ANSWER, return a JSON object "
              '{"faithful": 0..1, "supported_claims": int, "unsupported_claims": int} where faithful '
              "is the fraction of answer claims directly supported by CONTEXT. Output JSON only.")


def _answer(query: str, ctx: str) -> str:
    return _chat([{"role": "system", "content": _ANSWER_SYS},
                  {"role": "user", "content": f"CONTEXT:\n{ctx or '(none)'}\n\nQUESTION: {query}"}])


def _judge(query: str, ctx: str, ans: str) -> dict:
    out = _chat([{"role": "system", "content": _JUDGE_SYS},
                 {"role": "user", "content": f"QUESTION: {query}\n\nCONTEXT:\n{ctx or '(none)'}\n\nANSWER:\n{ans}"}],
                max_tokens=120)
    try:
        return json.loads(out[out.find("{"): out.rfind("}") + 1])
    except Exception:
        return {"faithful": None, "raw": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="number of gold queries to score")
    a = ap.parse_args()
    for v in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"):
        if v not in os.environ:
            raise SystemExit(f"missing env var {v} — set your Azure key/endpoint/deployment first.")

    gold = [json.loads(l) for l in open(Path(__file__).parent / "gold_queries.jsonl")][: a.n]
    done = set()
    if _OUT.exists():
        done = {json.loads(l)["id"] for l in open(_OUT)}
    R = Retriever()
    all_record_ids = [r[0] for r in R.store.db.execute("SELECT id FROM diseases").fetchall()]
    rng = random.Random(42)

    with open(_OUT, "a", encoding="utf-8") as out:
        for g in gold:
            if g["id"] in done:
                continue
            res = R.retrieve(g["query"])
            ctx = _context(res["results"], res["records"])
            wrong_id = rng.choice([i for i in all_record_ids if i not in g["expected_record_ids"]])
            wrong_res = R.retrieve(R.store.get_record(wrong_id)["name"])
            wrong_ctx = _context(wrong_res["results"], wrong_res["records"])

            ans_with = _answer(g["query"], ctx)
            ans_blank = _answer(g["query"], "")
            ans_wrong = _answer(g["query"], wrong_ctx)
            jf_with = _judge(g["query"], ctx, ans_with)
            jf_blank = _judge(g["query"], ctx, ans_blank)
            sim = float(R.embedder.model.similarity(
                R.embedder.encode([ans_with]), R.embedder.encode([ans_blank]))[0][0])
            rec = {"id": g["id"], "query": g["query"], "flags": res["flags"],
                   "faithful_with": jf_with.get("faithful"), "faithful_blank": jf_blank.get("faithful"),
                   "divergence_with_vs_blank": round(1 - sim, 3),
                   "ans_with": ans_with, "ans_blank": ans_blank, "ans_wrong": ans_wrong}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print(f"{g['id']}: faithful_with={rec['faithful_with']} blank={rec['faithful_blank']} "
                  f"divergence={rec['divergence_with_vs_blank']}")

    rows = [json.loads(l) for l in open(_OUT)]
    fw = [r["faithful_with"] for r in rows if isinstance(r["faithful_with"], (int, float))]
    fb = [r["faithful_blank"] for r in rows if isinstance(r["faithful_blank"], (int, float))]
    if fw and fb:
        dw, db = sum(fw) / len(fw), sum(fb) / len(fb)
        print(f"\nmean faithfulness WITH={dw:.3f}  BLANK={db:.3f}  Δ={dw - db:+.3f} "
              f"({'uses KB' if dw > db else 'no KB effect'})")


if __name__ == "__main__":
    main()
