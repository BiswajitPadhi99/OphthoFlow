from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    from .schema import (
        SCHEMA_VERSION, VALID_REGISTERS, read_jsonl, NormalizedRecord,
        NormalizedChunk, Manifest,
    )
    from .taxonomy import CANONICAL_SECTION_TYPES, is_clinical
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contract.schema import (
        SCHEMA_VERSION, VALID_REGISTERS, read_jsonl, NormalizedRecord,
        NormalizedChunk, Manifest,
    )
    from contract.taxonomy import CANONICAL_SECTION_TYPES, is_clinical

_RECORD_REQUIRED = ("id", "name", "slug", "source", "source_url", "register", "license")
_CHUNK_REQUIRED = (
    "id", "record_id", "name", "source", "source_url", "register",
    "section_type", "section_heading", "clinical", "text",
)
_MANIFEST_REQUIRED = (
    "source", "register", "license", "schema_version", "extracted_at",
    "n_records", "n_chunks", "content_hash",
)


def validate_interchange(extracted_dir: str | Path) -> list[str]:
    d = Path(extracted_dir)
    errors: list[str] = []

    rec_path, chunk_path, man_path = d / "records.jsonl", d / "chunks.jsonl", d / "manifest.json"
    for p in (rec_path, chunk_path, man_path):
        if not p.exists():
            errors.append(f"missing interchange file: {p.name}")
    if errors:
        return errors

    records = read_jsonl(rec_path)
    chunks = read_jsonl(chunk_path)
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    for k in _MANIFEST_REQUIRED:
        if k not in manifest:
            errors.append(f"manifest missing field: {k}")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version mismatch: manifest={manifest.get('schema_version')!r} "
            f"lib={SCHEMA_VERSION!r}"
        )
    if manifest.get("register") not in VALID_REGISTERS:
        errors.append(f"manifest register not tagged/valid: {manifest.get('register')!r}")
    if manifest.get("n_records") != len(records):
        errors.append(f"manifest n_records={manifest.get('n_records')} != actual {len(records)}")
    if manifest.get("n_chunks") != len(chunks):
        errors.append(f"manifest n_chunks={manifest.get('n_chunks')} != actual {len(chunks)}")

    record_ids: set[str] = set()
    for i, r in enumerate(records):
        for k in _RECORD_REQUIRED:
            if k not in r or r[k] in (None, ""):
                errors.append(f"record[{i}] missing/empty required field: {k}")
        rid = r.get("id")
        if rid in record_ids:
            errors.append(f"duplicate record id: {rid}")
        if rid is not None:
            record_ids.add(rid)
        if r.get("register") not in VALID_REGISTERS:
            errors.append(f"record {rid}: invalid register {r.get('register')!r}")

    chunk_ids: set[str] = set()
    for i, c in enumerate(chunks):
        if "embedding" in c:
            errors.append(f"chunk[{i}] {c.get('id')}: embedding present in interchange (forbidden)")
        for k in _CHUNK_REQUIRED:
            if k not in c:
                errors.append(f"chunk[{i}] missing required field: {k}")
        cid = c.get("id")
        if cid in chunk_ids:
            errors.append(f"duplicate chunk id: {cid}")
        if cid is not None:
            chunk_ids.add(cid)
        st = c.get("section_type")
        if st not in CANONICAL_SECTION_TYPES:
            errors.append(f"chunk {cid}: section_type {st!r} not in canonical taxonomy")
        elif bool(c.get("clinical")) != is_clinical(st):
            errors.append(
                f"chunk {cid}: clinical={c.get('clinical')} disagrees with taxonomy "
                f"for section_type {st!r} (expected {is_clinical(st)})"
            )
        if c.get("register") not in VALID_REGISTERS:
            errors.append(f"chunk {cid}: invalid register {c.get('register')!r}")
        if c.get("record_id") not in record_ids:
            errors.append(f"chunk {cid}: record_id {c.get('record_id')!r} has no matching record")

    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m contract.validate_interchange <extracted_dir>", file=sys.stderr)
        return 2
    errors = validate_interchange(argv[1])
    if errors:
        print(f"FAIL ({len(errors)} error(s)) for {argv[1]}:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"PASS: {argv[1]} conforms to schema_version {SCHEMA_VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
