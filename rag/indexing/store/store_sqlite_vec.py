from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import sqlite_vec

_JSON_COLS_REC = ("synonyms", "structured_fields", "sections_present", "modalities",
                  "associations", "icd10", "snomed", "raw_meta")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path))
    db.row_factory = sqlite3.Row
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    return db


class KBStore:
    def __init__(self, path: Path, dim: int):
        self.path = Path(path)
        self.dim = dim
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = _connect(self.path)

    def create_schema(self, fresh: bool = True) -> None:
        c = self.db
        if fresh:
            for t in ("chunks_fts", "chunks_vec", "chunks", "diseases", "vocab", "meta"):
                c.execute(f"DROP TABLE IF EXISTS {t}")
        c.execute("""CREATE TABLE diseases(
            id TEXT PRIMARY KEY, name TEXT, slug TEXT, source TEXT, source_url TEXT,
            register TEXT, license TEXT, last_updated TEXT, description TEXT,
            synonyms TEXT, structured_fields TEXT, sections_present TEXT, modalities TEXT,
            associations TEXT, icd10 TEXT, snomed TEXT, raw_meta TEXT, n_chunks INTEGER)""")
        c.execute("""CREATE TABLE chunks(
            rowid INTEGER PRIMARY KEY, id TEXT UNIQUE, record_id TEXT, name TEXT,
            source TEXT, source_url TEXT, register TEXT, section_type TEXT,
            section_heading TEXT, text TEXT, token_estimate INTEGER)""")
        c.execute("CREATE INDEX ix_chunks_record ON chunks(record_id)")
        c.execute("CREATE INDEX ix_chunks_register ON chunks(register)")
        c.execute("CREATE INDEX ix_chunks_section ON chunks(section_type)")
        c.execute(f"CREATE VIRTUAL TABLE chunks_vec USING vec0(embedding float[{self.dim}])")
        c.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text)")
        c.execute("CREATE TABLE vocab(abbr TEXT PRIMARY KEY, expansion TEXT)")
        c.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        c.commit()

    def add_records(self, records: list[dict]) -> None:
        rows = []
        for r in records:
            rows.append(tuple(
                [r.get("id"), r.get("name"), r.get("slug"), r.get("source"), r.get("source_url"),
                 r.get("register"), r.get("license"), r.get("last_updated"), r.get("description")]
                + [json.dumps(r.get(k), ensure_ascii=False) for k in _JSON_COLS_REC]
                + [r.get("n_chunks", 0)]))
        self.db.executemany(
            "INSERT OR REPLACE INTO diseases VALUES (" + ",".join("?" * 18) + ")", rows)
        self.db.commit()

    def add_chunks(self, chunks: list[dict], embeddings) -> None:
        assert len(chunks) == len(embeddings)
        cur = self.db
        for ch, vec in zip(chunks, embeddings):
            cur.execute(
                "INSERT INTO chunks(id,record_id,name,source,source_url,register,"
                "section_type,section_heading,text,token_estimate) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ch["id"], ch["record_id"], ch["name"], ch["source"], ch["source_url"],
                 ch["register"], ch["section_type"], ch["section_heading"], ch["text"],
                 ch.get("token_estimate", 0)))
            rowid = cur.execute("SELECT last_insert_rowid()").fetchone()[0]
            cur.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)",
                        (rowid, sqlite_vec.serialize_float32(list(map(float, vec)))))
            cur.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (rowid, ch["text"]))
        self.db.commit()

    def add_vocab(self, vocab: dict) -> None:
        self.db.executemany("INSERT OR IGNORE INTO vocab VALUES (?,?)", list(vocab.items()))
        self.db.commit()

    def set_meta(self, **kv) -> None:
        self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)",
                            [(k, str(v)) for k, v in kv.items()])
        self.db.commit()

    def dense_search(self, query_vec, k: int) -> list[tuple[int, float]]:
        rows = self.db.execute(
            "SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ? "
            "ORDER BY distance", (sqlite_vec.serialize_float32(list(map(float, query_vec))), k)
        ).fetchall()
        return [(r["rowid"], r["distance"]) for r in rows]

    @staticmethod
    def fts_query(text: str) -> str:
        toks = _TOKEN_RE.findall(text)
        return " OR ".join(toks) if toks else '""'

    def bm25_search(self, query_text: str, k: int) -> list[tuple[int, float]]:
        match = self.fts_query(query_text)
        if match == '""':
            return []
        rows = self.db.execute(
            "SELECT rowid, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? "
            "ORDER BY s LIMIT ?", (match, k)).fetchall()
        return [(r["rowid"], r["s"]) for r in rows]

    def get_chunks_by_rowids(self, rowids: list[int]) -> dict[int, dict]:
        if not rowids:
            return {}
        q = "SELECT * FROM chunks WHERE rowid IN (%s)" % ",".join("?" * len(rowids))
        return {r["rowid"]: dict(r) for r in self.db.execute(q, rowids).fetchall()}

    def get_record(self, record_id: str) -> dict | None:
        r = self.db.execute("SELECT * FROM diseases WHERE id = ?", (record_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        for k in _JSON_COLS_REC:
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d

    def find_records_by_name(self, text: str, limit: int = 10) -> list[dict]:
        like = f"%{text.lower()}%"
        rows = self.db.execute(
            "SELECT id, name, slug, register, source FROM diseases "
            "WHERE lower(name) LIKE ? OR lower(slug) LIKE ? OR lower(synonyms) LIKE ? LIMIT ?",
            (like, like, like, limit)).fetchall()
        return [dict(r) for r in rows]

    def get_record_chunks(self, record_id: str, section_type: str | None = None) -> list[dict]:
        if section_type:
            rows = self.db.execute(
                "SELECT * FROM chunks WHERE record_id = ? AND section_type = ? ORDER BY rowid",
                (record_id, section_type)).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM chunks WHERE record_id = ? ORDER BY rowid", (record_id,)).fetchall()
        return [dict(r) for r in rows]

    def find_records_by_modality(self, modality: str, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, name, register, modalities FROM diseases WHERE modalities LIKE ? LIMIT ?",
            (f'%"{modality}"%', limit)).fetchall()
        return [dict(r) for r in rows]

    def expand_vocab(self, token: str) -> str | None:
        r = self.db.execute("SELECT expansion FROM vocab WHERE abbr = ?", (token.upper(),)).fetchone()
        return r["expansion"] if r else None

    def all_vocab(self) -> dict[str, str]:
        return {r["abbr"]: r["expansion"] for r in self.db.execute("SELECT abbr, expansion FROM vocab")}

    def counts(self) -> dict:
        n_rec = self.db.execute("SELECT COUNT(*) FROM diseases").fetchone()[0]
        n_ch = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_vec = self.db.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]
        return {"records": n_rec, "chunks": n_ch, "vectors": n_vec}

    def close(self) -> None:
        self.db.close()
