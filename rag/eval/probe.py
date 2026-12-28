from __future__ import annotations

from indexing.retrieve import Retriever, _rrf
from indexing import config as C


def _rank_of(results, name_substr):
    for i, r in enumerate(results):
        if name_substr.lower() in r["name"].lower():
            return i + 1
    return None


def main():
    R = Retriever()
    print("store counts:", R.store.counts(), "\n")

    probes = [
        ("CRVO treatment", "central retinal vein occlusion"),
        ("anti-VEGF injections for wet AMD", "macular degeneration"),
        ("GATT goniotomy", "trabeculectomy"),
        ("treatment of acanthamoeba keratitis", "acanthamoeba"),
        ("what should I do about eye floaters", "floaters"),
    ]

    print("=== dense-only vs hybrid: rank of expected record (lower=better) ===")
    for q, exp in probes:
        a = R.analyze(q)
        qv = R.embedder.encode([a["expanded"]])[0]
        dense = R.store.dense_search(qv, C.K_DENSE)
        bm = R.store.bm25_search(a["expanded"], C.K_BM25)
        d_rows = R.store.get_chunks_by_rowids([r for r, _ in dense])
        d_results = [d_rows[r] for r, _ in dense if r in d_rows]
        fused = sorted(_rrf([dense, bm], C.RRF_K).items(), key=lambda x: -x[1])
        h_rows = R.store.get_chunks_by_rowids([r for r, _ in fused])
        h_results = [h_rows[r] for r, _ in fused if r in h_rows]
        dr, hr = _rank_of(d_results, exp), _rank_of(h_results, exp)
        flag = "hybrid better" if (hr or 999) < (dr or 999) else ("tie" if hr == dr else "dense better")
        print(f"  {q!r:42}  dense={dr}  hybrid={hr}   [{flag}]")

    print("\n=== full retrieve() top-3 + route + flags ===")
    for q, _ in probes:
        res = R.retrieve(q)
        f = [k for k, v in res["flags"].items() if v]
        print(f"\nQ: {q!r}  route={res['route']}  flags={f or 'none'}  "
              f"top_cosine={res['stats'].get('top_cosine')}")
        for r in res["results"][:3]:
            print(f"   [{r['register']:9}|{r['section_type']:13}] {r['name'][:34]:34} "
                  f"score={r['score']} cos={r['cosine']}  {r['section_heading'][:30]!r}")


if __name__ == "__main__":
    main()
