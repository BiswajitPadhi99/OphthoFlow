from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..')))

import argparse
import json
from collections import Counter
from datetime import datetime, timezone

import httpx

from . import config as C
from . import acquire, extract
from contract.schema import SCHEMA_VERSION, Manifest, compute_content_hash, write_jsonl
from contract.validate_interchange import validate_interchange


def _emit(records, chunks, vocab) -> None:
    C.EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(C.EXTRACTED_DIR / "records.jsonl", [r.to_dict() for r in records])
    write_jsonl(C.EXTRACTED_DIR / "chunks.jsonl", [c.to_dict() for c in chunks])
    (C.EXTRACTED_DIR / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = Manifest(
        source=C.SOURCE, register=C.REGISTER, license=C.LICENSE,
        schema_version=SCHEMA_VERSION,
        extracted_at=datetime.now(timezone.utc).isoformat(),
        n_records=len(records), n_chunks=len(chunks),
        content_hash=compute_content_hash(records, chunks),
    )
    (C.EXTRACTED_DIR / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def _write_readme(records, chunks, vocab, dry: bool) -> None:
    per_type = Counter(c.section_type for c in chunks)
    clin = Counter(c.section_type for c in chunks if c.clinical)
    mods = Counter(m for r in records for m in r.modalities)
    with_icd = sum(1 for r in records if r.icd10)
    with_ext = sum(1 for r in records if r.structured_fields.get("external_ids"))
    null_lu = sum(1 for r in records if not r.last_updated)
    lines = [
        f"# EyeWiki — {C.NAME} (auto-generated)", "",
        f"_Generated {datetime.now(timezone.utc).date().isoformat()}"
        + ("  **(DRY RUN — partial)**" if dry else "") + "._", "",
        "## Source identity",
        f"- **Name:** {C.NAME}",
        f"- **Base URL:** {C.BASE_URL}",
        f"- **Audience / register:** `{C.REGISTER}`",
        f"- **License:** {C.LICENSE}",
        f"- **Acquisition method:** MediaWiki API ({C.API}) — `list=categorymembers` to "
        "enumerate, `action=parse` for content. API-first (no HTML scraping of the index).", "",
        "## Discovered structure",
        f"- **Enumeration handle:** `Category:Articles` via `categorymembers` (cmcontinue paging).",
        "- **Entity model:** 1 record per article (standalone; no merging).",
        "- **Structured fields:** `{{Infobox disease}}` → `icd10` + `structured_fields.external_ids` "
        "(ICD9/OMIM/MeshID/MedlinePlus/DiseasesDB); `{{Article}}` → subspecialty, `Date reviewed` "
        "→ `last_updated`, `Meta description` → `description`.",
        "- **Section walk:** rendered HTML headings (`h2/h3 > span.mw-headline`); keyword "
        "classification with **parent-inheritance** for nested subsections (trial/technique names).",
        "- **Stripped:** `sup.reference`, `[edit]`, TOC, `ol.references`, infobox/nav tables; "
        "**References section dropped**; Additional Resources kept as `clinical=False`.", "",
        "## Coverage stats",
        f"- **Records:** {len(records)}",
        f"- **Chunks:** {len(chunks)}  (clinical {sum(c.clinical for c in chunks)} / "
        f"quarantined {sum(not c.clinical for c in chunks)})",
        f"- **Records with ICD-10:** {with_icd}/{len(records)}  |  with external_ids: {with_ext}",
        f"- **Records missing last_updated:** {null_lu}", "",
        "### Chunks per section_type",
    ]
    for st, n in sorted(per_type.items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{st}`: {n}  (clinical {clin.get(st, 0)})")
    lines += ["", "### Modalities detected (top 15)", ""]
    lines += [f"- `{m}`: {n}" for m, n in mods.most_common(15)] or ["- (none)"]
    lines += [
        "", "## Quirks & caveats",
        "- MediaWiki 1.39 has no `div.mw-heading` wrapper (1.40+) — headings are `h2/h3` + "
        "`span.mw-headline`.",
        "- Article templates vary: disease (AAO template), drug (Mechanism/Adverse/Trials), "
        "procedure (techniques). Parent-inheritance keeps nested subsections on-type.",
        "- ICD/OMIM/etc. are often blank in the infobox — captured when present, never fabricated.",
        "- Register = `clinician`; must not cross with patient sources at retrieval.", "",
        "## Re-run",
        "```bash",
        _os.path.expandvars("cd ${EYEAI_ROOT}/rag"),
        _os.path.expandvars("${EYEAI_ENVS}/ophthoflow/bin/python -m sources.eyewiki.build            # full"),
        _os.path.expandvars("${EYEAI_ENVS}/ophthoflow/bin/python -m sources.eyewiki.build --limit 3  # dry run"),
        "```", "",
    ]
    (C.EXTRACTED_DIR.parent / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run(limit: int | None = None, only: list[str] | None = None) -> int:
    with httpx.Client(headers={"User-Agent": C.USER_AGENT}) as client:
        if only:
            titles = only
        else:
            titles = acquire.enumerate_articles(client)
            print(f"enumerated {len(titles)} articles in {C.CATEGORY}")
            if limit:
                titles = titles[:limit]

        records, chunks, vocab = [], [], {}
        for n, title in enumerate(titles, 1):
            try:
                parse = acquire.fetch_article(client, title)
                if not parse:
                    print(f"  [skip] no parse for {title!r}")
                    continue
                rec, chs, _ = extract.build_record(title, parse)
            except Exception as e:
                print(f"  [error] {title!r}: {e}")
                continue
            records.append(rec)
            chunks.extend(chs)
            if n <= 5 or n % 200 == 0:
                print(f"  [{n}/{len(titles)}] {title!r}: {rec.n_chunks} chunks, "
                      f"icd10={rec.icd10}, sections={rec.sections_present}")

    _emit(records, chunks, vocab)
    errors = validate_interchange(C.EXTRACTED_DIR)
    _write_readme(records, chunks, vocab, bool(limit or only))
    if errors:
        print(f"\nVALIDATION FAILED ({len(errors)}):")
        for e in errors[:20]:
            print("  -", e)
        return 1
    print(f"\nVALIDATION PASSED: {len(records)} records / {len(chunks)} chunks → {C.EXTRACTED_DIR}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the EyeWiki source interchange.")
    ap.add_argument("--limit", type=int, default=None, help="dry run on first N articles")
    ap.add_argument("--records", type=str, default=None, help="comma-separated article titles only")
    a = ap.parse_args()
    only = [s.strip() for s in a.records.split(",")] if a.records else None
    return run(limit=a.limit, only=only)


if __name__ == "__main__":
    raise SystemExit(main())
