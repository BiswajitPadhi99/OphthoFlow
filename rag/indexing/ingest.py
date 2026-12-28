from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from . import config as C
from .embed import Embedder
from .store.store_sqlite_vec import KBStore
from contract.schema import read_jsonl
from contract.validate_interchange import validate_interchange


def _discover() -> list[Path]:
    return sorted(C.REPO_ROOT.glob(C.SOURCES_GLOB))


def run(model: str, dim: int, store_path: Path) -> int:
    dirs = _discover()
    if not dirs:
        print("no sources found under", C.SOURCES_GLOB)
        return 1

    all_records, all_clinical, vocab, per_source = [], [], {}, {}
    for d in dirs:
        errors = validate_interchange(d)
        if errors:
            print(f"VALIDATION FAILED for {d} ({len(errors)}):")
            for e in errors[:10]:
                print("  -", e)
            return 1
        records = read_jsonl(d / "records.jsonl")
        chunks = read_jsonl(d / "chunks.jsonl")
        clinical = [c for c in chunks if c.get("clinical")]
        all_records.extend(records)
        all_clinical.extend(clinical)
        vpath = d / "vocab.json"
        if vpath.exists():
            v = json.loads(vpath.read_text(encoding="utf-8"))
            if isinstance(v, dict):
                vocab.update(v)
        src = records[0]["source"] if records else d.parent.name
        per_source[src] = {"records": len(records), "chunks_total": len(chunks),
                           "chunks_clinical": len(clinical)}
        print(f"  {src}: {len(records)} records, {len(clinical)}/{len(chunks)} clinical chunks")

    print(f"\nembedding {len(all_clinical)} clinical chunks with {model} ...")
    embedder = Embedder(model_name=model, expected_dim=dim)
    vecs = embedder.encode([c["text"] for c in all_clinical], show=True)

    print(f"building store at {store_path} (dim {embedder.dim}) ...")
    store = KBStore(store_path, dim=embedder.dim)
    store.create_schema(fresh=True)
    store.add_records(all_records)
    store.add_chunks(all_clinical, vecs)
    store.add_vocab(vocab)
    store.set_meta(embedder=model, dim=embedder.dim,
                   built_at=datetime.now(timezone.utc).isoformat(),
                   n_records=len(all_records), n_chunks=len(all_clinical))
    counts = store.counts()

    report = {"embedder": model, "dim": embedder.dim, "store": str(store_path),
              "totals": counts, "vocab": len(vocab), "per_source": per_source}
    (C.REPO_ROOT / "logs").mkdir(exist_ok=True)
    rp = C.REPO_ROOT / "logs" / f"ingest_report_{Path(store_path).stem}.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    store.close()

    assert counts["chunks"] == counts["vectors"] == len(all_clinical), counts
    print(f"\nINGEST OK: {counts} | vocab {len(vocab)} | report → {rp}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the unified KB store from interchange.")
    ap.add_argument("--model", default=C.EMBED_MODEL)
    ap.add_argument("--dim", type=int, default=C.EMBED_DIM)
    ap.add_argument("--store", default=str(C.STORE_PATH))
    a = ap.parse_args()
    return run(a.model, a.dim, Path(a.store))


if __name__ == "__main__":
    raise SystemExit(main())
