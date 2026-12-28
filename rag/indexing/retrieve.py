from __future__ import annotations

import re

from . import config as C
from .embed import Embedder
from .store.store_sqlite_vec import KBStore
from contract.taxonomy import detect_modalities

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")

_SECTION_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("differential",), "differential"),
    (("complication", "side effect"), "complications"),
    (("prognosis", "outcome", "survival"), "prognosis"),
    (("prevent", "prophylaxis"), "prevention"),
    (("risk factor", "risk"), "risk"),
    (("cause", "etiolog", "pathogen"), "causes"),
    (("pathophysiolog", "mechanism", "pathogenesis"), "pathophysiology"),
    (("symptom",), "symptoms"),
    (("sign", "finding", "exam"), "findings"),
    (("diagnos", "test", "workup", "imaging"), "diagnosis"),
    (("treat", "therap", "manage", "surger", "medication", "drug"), "treatment"),
    (("type of", "types of", "classif"), "types"),
    (("research", "trial", "study"), "research"),
]


def _rrf(lists: list[list[tuple[int, float]]], rrf_k: int) -> dict[int, float]:
    scores: dict[int, float] = {}
    for lst in lists:
        for rank, (rowid, _) in enumerate(lst):
            scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (rrf_k + rank + 1)
    return scores


class Retriever:
    def __init__(self, store_path=C.STORE_PATH, model=C.EMBED_MODEL, dim=C.EMBED_DIM,
                 embedder: Embedder | None = None):
        self.store = KBStore(store_path, dim=dim)
        self.embedder = embedder or Embedder(model_name=model, expected_dim=dim)
        self.vocab = self.store.all_vocab()
        self._names = []
        for r in self.store.db.execute("SELECT id, name, register FROM diseases").fetchall():
            self._names.append((r["id"], (r["name"] or "").lower(), r["register"]))

    def analyze(self, query: str) -> dict:
        q = query.lower()
        toks = _TOKEN_RE.findall(query)
        expansions = []
        for t in toks:
            exp = self.vocab.get(t.upper())
            if exp and exp.lower() not in q:
                expansions.append(exp)
        expanded = query + (" " + " ".join(expansions) if expansions else "")
        sections = sorted({st for keys, st in _SECTION_HINTS if any(k in q for k in keys)})
        diseases = sorted(
            (rid for rid, nm, _ in self._names if nm and len(nm) >= 4 and nm in q),
            key=lambda rid: -len(next(nm for i, nm, _ in self._names if i == rid)))
        return {"expanded": expanded, "expansions": expansions,
                "modalities": detect_modalities(query),
                "sections": sections, "disease_ids": diseases[:5]}

    def _build_spec(self, analysis: dict, intent: dict | None) -> dict:
        spec = {"register": None, "sections": analysis["sections"] or None,
                "disease_ids": analysis["disease_ids"] or None}
        if intent:
            for k in ("register", "sections", "disease_ids"):
                if intent.get(k):
                    spec[k] = intent[k]
        return spec

    def rank(self, query: str, intent: dict | None = None, *, mode="hybrid",
             use_rerank=True, register_mode=C.REGISTER_MODE, alpha=C.ALPHA,
             k=C.K_DENSE, n=C.N_FINAL) -> dict:
        analysis = self.analyze(query)
        spec = self._build_spec(analysis, intent)
        return self._hybrid(query, analysis, spec, k, k, alpha, register_mode,
                            C.MIN_TOP_SCORE, n, mode=mode, use_rerank=use_rerank)

    def retrieve(self, query: str, intent: dict | None = None, *,
                 k_dense=C.K_DENSE, k_bm25=C.K_BM25, alpha=C.ALPHA,
                 register_mode=C.REGISTER_MODE, min_top_score=C.MIN_TOP_SCORE,
                 n_final=C.N_FINAL, allow_widen=True) -> dict:
        analysis = self.analyze(query)
        spec = self._build_spec(analysis, intent)

        res = self._hybrid(query, analysis, spec, k_dense, k_bm25, alpha,
                           register_mode, min_top_score, n_final)
        if allow_widen and (res["flags"]["low_confidence"] or res["flags"]["entity_drift"]):
            wide = self._hybrid(query, analysis, {**spec, "disease_ids": None},
                                k_dense * 2, k_bm25 * 2, alpha, register_mode,
                                min_top_score, n_final, widen=True)
            wide["widened"] = True
            wide["route"] = "hybrid+widen"
            wide["analysis"] = analysis
            return wide
        res["route"] = "hybrid"
        res["analysis"] = analysis
        return res

    def _hybrid(self, query, analysis, spec, k_dense, k_bm25, alpha,
                register_mode, min_top_score, n_final, widen=False,
                mode="hybrid", use_rerank=True) -> dict:
        qvec = self.embedder.encode([analysis["expanded"]])[0]
        dense = self.store.dense_search(qvec, k_dense) if mode in ("hybrid", "dense") else []
        bm25 = self.store.bm25_search(analysis["expanded"], k_bm25) if mode in ("hybrid", "bm25") else []
        cos = {rid: 1.0 - (d * d) / 2.0 for rid, d in dense}
        fused = _rrf([lst for lst in (dense, bm25) if lst], C.RRF_K)
        if not fused:
            return {"results": [], "records": [], "flags": {**_empty_flags(), "low_confidence": True,
                    "thin_coverage": True}, "stats": {"n": 0, "top_cosine": 0.0}}

        rows = self.store.get_chunks_by_rowids(list(fused))
        max_rrf = max(fused.values())
        scored = []
        for rid, rrf_s in fused.items():
            ch = rows.get(rid)
            if not ch:
                continue
            rel = rrf_s / max_rrf
            mm = _meta_match(ch, spec)
            score = (alpha * rel + (1 - alpha) * mm) if use_rerank else rel
            if register_mode == "filter" and spec["register"] and ch["register"] != spec["register"]:
                continue
            if register_mode == "demote" and spec["register"] and ch["register"] != spec["register"]:
                score *= C.DEMOTE_FACTOR
            scored.append((score, rel, cos.get(rid), ch))
        scored.sort(key=lambda x: -x[0])
        final = scored[:n_final]

        results = [{**_chunk_view(ch), "score": round(s, 4),
                    "cosine": round(c, 4) if c is not None else None}
                   for s, rel, c, ch in final]
        top_cos = max((c for _, _, c, _ in final if c is not None), default=0.0)
        rec_ids = [r["record_id"] for r in results]
        srcs = {r["source"] for r in results}
        flags = {
            "low_confidence": top_cos < min_top_score,
            "register_mismatch": bool(spec["register"]) and bool(results)
                and results[0]["register"] != spec["register"],
            "section_mismatch": bool(spec["sections"]) and bool(results)
                and results[0]["section_type"] not in spec["sections"],
            "entity_drift": bool(spec["disease_ids"])
                and not any(rid in spec["disease_ids"] for rid in rec_ids),
            "thin_coverage": len(results) < C.THIN_COVERAGE_N
                or len(set(rec_ids)) <= 1 or len(srcs) <= 1 and len(results) < C.THIN_COVERAGE_N,
        }
        records = []
        for rid in dict.fromkeys(rec_ids[:3]):
            rec = self.store.get_record(rid)
            if rec:
                records.append({"id": rid, "name": rec["name"], "register": rec["register"],
                                "description": rec["description"],
                                "structured_fields": rec["structured_fields"],
                                "source_url": rec["source_url"]})
        return {"results": results, "records": records, "flags": flags,
                "stats": {"n": len(results), "top_cosine": round(top_cos, 4),
                          "n_dense": len(dense), "n_bm25": len(bm25), "widened": widen}}


def _meta_match(ch: dict, spec: dict) -> float:
    parts = []
    parts.append(0.5 if not spec["register"] else (1.0 if ch["register"] == spec["register"] else 0.0))
    parts.append(0.5 if not spec["sections"] else (1.0 if ch["section_type"] in spec["sections"] else 0.0))
    parts.append(0.5 if not spec["disease_ids"] else (1.0 if ch["record_id"] in spec["disease_ids"] else 0.0))
    return sum(parts) / len(parts)


def _chunk_view(ch: dict) -> dict:
    return {"id": ch["id"], "record_id": ch["record_id"], "name": ch["name"],
            "source": ch["source"], "source_url": ch["source_url"], "register": ch["register"],
            "section_type": ch["section_type"], "section_heading": ch["section_heading"],
            "text": ch["text"]}


def _empty_flags() -> dict:
    return {"low_confidence": False, "register_mismatch": False, "section_mismatch": False,
            "entity_drift": False, "thin_coverage": False}
