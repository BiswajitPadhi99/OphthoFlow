from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))

import argparse
import json
import os
import re

os.environ.setdefault("HF_HOME", _os.path.expandvars("${EYEAI_DATA}/hf_cache"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from indexing.retrieve import Retriever

MODEL_DIR = _os.path.expandvars("${EYEAI_DATA}/models/Qwen3-14B")

PLANNER_SYS = (
    "You are the retrieval planner for an ophthalmology knowledge assistant backed by a "
    "hybrid (dense + BM25) search index over patient (NEI) and clinician (EyeWiki) eye-disease "
    "content. Given the user's question, decide what to search for. Respond with ONLY a JSON "
    "object:\n"
    '{"search_query": "<concise query for retrieval, expand abbreviations>", '
    '"register": "patient" | "clinician" | null, '
    '"sections": [<any of: overview,symptoms,causes,risk,diagnosis,treatment,prevention,'
    "complications,prognosis,differential,findings,types,research>]}\n"
    "register = patient for lay/plain-language needs, clinician for professional/clinical depth, "
    "null if unclear. sections = the answer's likely section(s), or [] if unsure. These are SOFT "
    "hints; the search covers the whole corpus regardless."
)
ANSWER_SYS = (
    "You are an ophthalmology assistant. Answer the user's question using ONLY the CONTEXT "
    "passages provided. Cite the source URL in brackets after the facts it supports. If the "
    "context is insufficient, say so plainly — do not invent facts. Be concise and accurate."
)

DEFAULT_QUERIES = [
    "What is glaucoma?",
    "clinical management of primary open-angle glaucoma",
    "CRVO treatment",
    "sudden painless loss of vision in one eye",
    "can glaucoma be prevented",
]


def load_llm():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16)
    model.to("cuda")
    model.eval()
    return tok, model


def generate(tok, model, system: str, user: str, max_new=640, think=True):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=think)
    inputs = tok([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=True,
                             temperature=0.6, top_p=0.95, top_k=20,
                             pad_token_id=tok.eos_token_id)
    gen = out[0][inputs.input_ids.shape[1]:]
    full = tok.decode(gen, skip_special_tokens=True).strip()
    if "</think>" in full:
        reasoning, answer = full.split("</think>", 1)
        return reasoning.replace("<think>", "").strip(), answer.strip()
    return "", full


def _parse_intent(planner_out: str) -> dict:
    m = re.search(r"\{.*\}", planner_out, re.S)
    if not m:
        return {"search_query": None, "register": None, "sections": []}
    try:
        d = json.loads(m.group(0))
    except Exception:
        return {"search_query": None, "register": None, "sections": []}
    return {"search_query": d.get("search_query"),
            "register": d.get("register") if d.get("register") in ("patient", "clinician") else None,
            "sections": d.get("sections") or []}


def trace(tok, model, R, query: str, out):
    def emit(s=""):
        print(s); out.write(s + "\n")

    emit("\n" + "=" * 100)
    emit(f"USER QUERY: {query}")

    emit("\n--- STAGE 1: LLM PLANNER (produces retrieval query + intent) ---")
    emit(f"[SYSTEM PROMPT]\n{PLANNER_SYS}")
    p_reason, p_out = generate(tok, model, PLANNER_SYS, query, max_new=512)
    emit(f"\n[LLM REASONING]\n{p_reason or '(none)'}")
    emit(f"\n[PLANNER OUTPUT]\n{p_out}")
    intent = _parse_intent(p_out)
    search_q = intent["search_query"] or query
    emit(f"\n[RETRIEVAL QUERY] {search_q!r}")
    emit(f"[INTENT HINTS] register={intent['register']} sections={intent['sections']}")

    emit("\n--- STAGE 2: DETERMINISTIC RETRIEVAL (hybrid; no LLM) ---")
    res = R.retrieve(search_q, intent={"register": intent["register"], "sections": intent["sections"]})
    emit(f"[ROUTING] route={res['route']}  flags={[k for k,v in res['flags'].items() if v] or 'none'}  "
         f"stats={res['stats']}")
    emit(f"[ANALYZER] expanded={res['analysis']['expanded']!r}  "
         f"detected_sections={res['analysis']['sections']}  "
         f"detected_disease_ids={res['analysis']['disease_ids']}")
    emit("[RETRIEVED CONTEXT — top 5]")
    ctx_blocks = []
    for r in res["results"][:5]:
        emit(f"   • [{r['register']}|{r['section_type']}] {r['name']} — {r['section_heading']}  "
             f"(cos={r['cosine']}, score={r['score']})  {r['source_url']}")
        ctx_blocks.append(f"[{r['name']} · {r['section_heading']} · {r['source_url']}]\n{r['text'][:700]}")
    context = "\n\n".join(ctx_blocks)

    emit("\n--- STAGE 3: LLM ANSWER (grounded in retrieved context) ---")
    emit(f"[SYSTEM PROMPT]\n{ANSWER_SYS}")
    a_reason, answer = generate(tok, model, ANSWER_SYS,
                                f"CONTEXT:\n{context}\n\nQUESTION: {query}", max_new=700)
    emit(f"\n[LLM REASONING]\n{a_reason or '(none)'}")
    emit(f"\n[LLM RESPONSE]\n{answer}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", action="append", help="custom query (repeatable)")
    a = ap.parse_args()
    queries = a.query or DEFAULT_QUERIES

    print("loading retriever (PubMedBERT + store) ...")
    R = Retriever()
    print(f"loading Qwen3-14B from {MODEL_DIR} on GPU ...")
    tok, model = load_llm()
    print("ready.\n")

    trace_path = os.path.join(os.path.dirname(__file__), "rag_qwen_trace.txt")
    with open(trace_path, "w", encoding="utf-8") as out:
        for q in queries:
            trace(tok, model, R, q, out)
    print(f"\n\ntrace saved → {trace_path}")


if __name__ == "__main__":
    main()
