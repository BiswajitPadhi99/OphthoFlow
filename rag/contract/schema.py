from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any

SCHEMA_VERSION = "1.0"

VALID_REGISTERS = ("patient", "clinician")


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    s = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return s or "untitled"


def make_record_id(source: str, slug: str) -> str:
    return f"{source}:{slug}"


def make_chunk_id(record_id: str, section_type: str, i: int) -> str:
    return f"{record_id}#{section_type}#{i}"


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4)) if text else 0


@dataclass
class NormalizedRecord:
    id: str
    name: str
    slug: str
    source: str
    source_url: str
    register: str
    license: str
    last_updated: str | None = None
    description: str = ""
    synonyms: list[str] = field(default_factory=list)
    structured_fields: dict[str, Any] = field(default_factory=dict)
    sections_present: list[str] = field(default_factory=list)
    modalities: list[str] = field(default_factory=list)
    associations: list[str] = field(default_factory=list)
    icd10: list[str] = field(default_factory=list)
    snomed: list[str] = field(default_factory=list)
    raw_meta: dict[str, Any] = field(default_factory=dict)
    n_chunks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NormalizedRecord":
        return cls(**{k: d[k] for k in _FIELDS[cls] if k in d})


@dataclass
class NormalizedChunk:
    id: str
    record_id: str
    name: str
    source: str
    source_url: str
    register: str
    section_type: str
    section_heading: str
    clinical: bool
    text: str
    token_estimate: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NormalizedChunk":
        return cls(**{k: d[k] for k in _FIELDS[cls] if k in d})


@dataclass
class Manifest:
    source: str
    register: str
    license: str
    schema_version: str
    extracted_at: str
    n_records: int
    n_chunks: int
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Manifest":
        return cls(**{k: d[k] for k in _FIELDS[cls] if k in d})


_FIELDS = {
    NormalizedRecord: tuple(NormalizedRecord.__dataclass_fields__),
    NormalizedChunk: tuple(NormalizedChunk.__dataclass_fields__),
    Manifest: tuple(Manifest.__dataclass_fields__),
}


def compute_content_hash(
    records: list[NormalizedRecord], chunks: list[NormalizedChunk]
) -> str:
    h = hashlib.sha256()
    for rid in sorted(r.id for r in records):
        h.update(rid.encode())
        h.update(b"\x00")
    for cid in sorted(c.id for c in chunks):
        h.update(cid.encode())
        h.update(b"\x00")
    for c in sorted(chunks, key=lambda x: x.id):
        h.update(c.text.encode())
        h.update(b"\x01")
    return h.hexdigest()


def write_jsonl(path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
