from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..')))

import argparse
import json
from datetime import datetime, timezone

import httpx

from . import config as C
from . import acquire, extract
from contract.schema import (
    SCHEMA_VERSION, Manifest, compute_content_hash, write_jsonl,
)
from contract.validate_interchange import validate_interchange


def _emit(records, chunks, vocab, errors) -> None:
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
    from collections import Counter
    per_type = Counter(c.section_type for c in chunks)
    clin = Counter(c.section_type for c in chunks if c.clinical)
    mods = Counter(m for r in records for m in r.modalities)
    null_lu = sum(1 for r in records if not r.last_updated)
    aag = sum(1 for r in records if r.structured_fields.get("at_a_glance"))
    lines = [
        f"# NEI — {C.NAME} (auto-generated)",
        "",
        f"_Generated {datetime.now(timezone.utc).date().isoformat()}"
        + ("  **(DRY RUN — partial)**" if dry else "") + "._",
        "",
        "## Source identity",
        f"- **Name:** {C.NAME}",
        f"- **Base URL:** {C.BASE_URL}",
        f"- **Audience / register:** `{C.REGISTER}`",
        f"- **License:** {C.LICENSE}",
        "- **Acquisition method:** HTML over sitemap enumeration (Drupal 10; JSON:API "
        "disabled → no structured API). Raw cache on scratch, parse offline.",
        "",
        "## Discovered structure",
        f"- **Enumeration handle:** `{C.SITEMAP_INDEX}` → filter `{C.CANONICAL_PREFIX}` "
        "(the `/learn-about-eye-health/...` alias is dropped).",
        "- **Entity model:** 1 record per top-level condition; parent page + disease child "
        "pages merged by URL prefix.",
        f"- **Excluded subtree:** `{', '.join(sorted(C.EXCLUDE_SLUGS))}` (support-org directory).",
        "- **Per-page anatomy:** `<main id=\"main-content\">`; sections = `div.c-section` "
        "(`h2.c-section__heading` + `.c-text`); structured box = `div.c-at-a-glance__content` "
        "(key→value → `structured_fields.at_a_glance`); promo/CTA = `div.c-callout__content` "
        "→ quarantined `clinical=False`.",
        "- **Content boundaries:** footer chrome (Quick Links, Research and Training, About "
        "NEI…) is outside `<main>` and thus excluded by scoping.",
        "",
        "### Heading/slug → section_type mapping (specific before generic)",
        "Keyword rules on H2 heading, then child-slug prefix, then `other`. See "
        "`extract._HEADING_RULES` / `_SLUG_RULES`.",
        "",
        "## Coverage stats",
        f"- **Records:** {len(records)}",
        f"- **Chunks:** {len(chunks)}  (clinical {sum(c.clinical for c in chunks)} / "
        f"quarantined {sum(not c.clinical for c in chunks)})",
        f"- **Records with 'At a glance' box:** {aag}/{len(records)}",
        f"- **Abbreviations harvested:** {len(vocab)}",
        f"- **Records missing last_updated:** {null_lu} (null is correct when absent)",
        "",
        "### Chunks per section_type",
    ]
    for st, n in sorted(per_type.items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{st}`: {n}  (clinical {clin.get(st, 0)})")
    lines += ["", "### Modalities detected", ""]
    lines += [f"- `{m}`: {n}" for m, n in mods.most_common()] or ["- (none)"]
    lines += [
        "",
        "## Quirks & caveats",
        "- JSON:API (`/jsonapi`) returns 404 → HTML extraction is the only path.",
        "- `eye-health-organizations-database` (151 children, many Spanish) excluded as a "
        "non-clinical org directory.",
        "- `icd10`/`snomed` are empty — NEI does not publish codes; never fabricated.",
        "- Callout blocks (`Did you know?`, `Featured Resource:`, `*Resources`) are kept as "
        "`clinical=False` chunks (stored, not embedded).",
        "- Interchange is written to `sources/nei/extracted/` (small) for Layer-2 discovery; "
        "raw HTML cache lives on scratch.",
        "",
        "## Re-run",
        "```bash",
        _os.path.expandvars("cd ${EYEAI_ROOT}/rag"),
        _os.path.expandvars("${EYEAI_ENVS}/ophthoflow/bin/python -m sources.nei.build           # full"),
        _os.path.expandvars("${EYEAI_ENVS}/ophthoflow/bin/python -m sources.nei.build --limit 3 # dry run"),
        "```",
        "",
    ]
    (C.EXTRACTED_DIR.parent / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run(limit: int | None = None, only: list[str] | None = None) -> int:
    headers = {"User-Agent": C.USER_AGENT}
    with httpx.Client(headers=headers) as client:
        urls = acquire.enumerate_condition_urls(client)
        groups = acquire.group_by_record(urls)
        slugs = list(groups)
        if only:
            slugs = [s for s in slugs if s in only]
        if limit:
            slugs = slugs[:limit]
        print(f"records to build: {len(slugs)} (of {len(groups)} total) | "
              f"{sum(len(groups[s]['child_urls']) + (1 if groups[s]['parent_url'] else 0) for s in slugs)} pages")

        records, chunks, vocab = [], [], {}
        for slug in slugs:
            g = groups[slug]
            page_urls = ([g["parent_url"]] if g["parent_url"] else []) + g["child_urls"]
            html_by_url = {u: acquire.fetch(u, client) for u in page_urls}
            rec, chs, voc = extract.build_record(slug, g, html_by_url)
            records.append(rec)
            chunks.extend(chs)
            vocab.update(voc)
            print(f"  {slug}: {rec.n_chunks} chunks, sections={rec.sections_present}, "
                  f"modalities={rec.modalities}")

    errors = []
    _emit(records, chunks, vocab, errors)
    errors = validate_interchange(C.EXTRACTED_DIR)
    dry = bool(limit or only)
    _write_readme(records, chunks, vocab, dry)

    if errors:
        print(f"\nVALIDATION FAILED ({len(errors)}):")
        for e in errors[:20]:
            print("  -", e)
        return 1
    print(f"\nVALIDATION PASSED: {len(records)} records / {len(chunks)} chunks / "
          f"{len(vocab)} abbrevs → {C.EXTRACTED_DIR}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the NEI source interchange.")
    ap.add_argument("--limit", type=int, default=None, help="dry run on first N records")
    ap.add_argument("--records", type=str, default=None, help="comma-separated slugs only")
    a = ap.parse_args()
    only = [s.strip() for s in a.records.split(",")] if a.records else None
    return run(limit=a.limit, only=only)


if __name__ == "__main__":
    raise SystemExit(main())
