from __future__ import annotations

import re
from datetime import datetime

from bs4 import BeautifulSoup
from markdownify import markdownify as md

from . import config as C
from contract.schema import (
    NormalizedRecord, NormalizedChunk, make_record_id, make_chunk_id,
    estimate_tokens, slugify,
)
from contract.taxonomy import is_clinical, detect_modalities

_WS = re.compile(r"[ \t\f\v]+")
_BLANKS = re.compile(r"\n{3,}")


def _clean(text: str) -> str:
    text = _WS.sub(" ", text.replace("\xa0", " "))
    return _BLANKS.sub("\n\n", text).strip()


def _body_to_text(node) -> str:
    return _clean(md(str(node), heading_style="ATX", strip=["a", "img"]))


_HEADING_RULES: list[tuple[tuple[str, ...], str]] = [
    (("right away", "when to get help", "seek help", "emergency"), "red_flags"),
    (("other problems", "complication"), "complications"),
    (("latest research", "research", "clinical trial"), "research"),
    (("prevent", "reduce your risk", "reduce the risk", "protect your", "lower your risk"), "prevention"),
    (("types of", "type of"), "types"),
    (("symptom", "signs of", "warning sign"), "symptoms"),
    (("at risk", "risk factor", "who is at", "risk for"), "risk"),
    (("check for", "diagnos", "testing", "screening", "tested", "eye doctor check"), "diagnosis"),
    (("treatment", "surgery", "medicine", "injection", "laser", "eye drops",
      "supplement", "vitrectomy", "drops", "treat "), "treatment"),
    (("what causes", "causes", "cause of", "gene", "inherit", "autosomal", "mutation"), "causes"),
    (("how do", "how does", "forms?", "form?", "and the eye", "eye pressure", "what happens"), "pathophysiology"),
    (("living with", "coping", "tips for", "day-to-day"), "supplementary"),
    (("what is", "what are", "about", "overview", "definition"), "overview"),
]

_SLUG_RULES: list[tuple[tuple[str, ...], str]] = [
    (("types-",), "types"),
    (("symptoms-",), "symptoms"),
    (("causes-", "genes-", "gene-", "autosomal-", "search-genes"), "causes"),
    (("testing-", "tests-", "test-"), "diagnosis"),
    (("treatment", "surgery", "laser-", "injections-", "vitrectomy", "medicines",
      "nutritional-", "oral-", "drops"), "treatment"),
    (("research-", "clinical-"), "research"),
    (("prevent",), "prevention"),
    (("living-",), "supplementary"),
]


def classify_section(heading: str, page_slug: str) -> str:
    h = heading.lower()
    for keys, st in _HEADING_RULES:
        if any(k in h for k in keys):
            return st
    s = page_slug.lower()
    for keys, st in _SLUG_RULES:
        if any(s.startswith(k) or ("-" + k) in s or s == k.rstrip("-") for k in keys):
            return st
    return "other"


_LU_RE = re.compile(r"Last updated:\s*([A-Z][a-z]+ \d{1,2}, \d{4})")


def parse_last_updated(soup) -> str | None:
    m = _LU_RE.search(soup.get_text(" ", strip=True))
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%B %d, %Y").date().isoformat()
    except ValueError:
        return None


def parse_at_a_glance(main) -> dict[str, str]:
    box = main.select_one(C.SEL_AT_A_GLANCE)
    if not box:
        return {}
    out: dict[str, str] = {}
    for item in box.select(C.SEL_AAG_ITEM):
        label_el = item.select_one(C.SEL_AAG_LABEL)
        desc_el = item.select_one(C.SEL_AAG_DESC)
        if label_el and desc_el:
            key = _clean(label_el.get_text(" ", strip=True)).rstrip(":")
            val = _clean(desc_el.get_text(" ", strip=True))
            if key and val:
                out[key] = val
    return out


_ABBR_RE = re.compile(r"([A-Z][A-Za-z][A-Za-z \-]{3,60}?)\s*\(([A-Z][A-Za-z]?[A-Z]{1,5})\)")
_VOCAB_STOP = {"this", "the", "a", "an", "your", "these", "those", "that", "includes",
               "including", "such", "like", "called", "known", "and", "or", "with"}


def harvest_vocab(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for expansion, abbr in _ABBR_RE.findall(text):
        words = _clean(expansion).split()
        while words and words[0].lower().strip(",.;") in _VOCAB_STOP:
            words.pop(0)
        if not (2 <= len(words) <= 5) or not (2 <= len(abbr) <= 6) or not abbr.isupper():
            continue
        expansion = " ".join(words)
        initials = "".join(w[0].lower() for w in words)
        if not all(ch.lower() in initials for ch in abbr):
            continue
        out.setdefault(abbr, expansion)
    return out


def extract_associations(main, self_slug: str) -> list[str]:
    found: set[str] = set()
    for a in main.find_all("a", href=True):
        m = re.search(rf"{re.escape(C.CANONICAL_PREFIX)}([a-z0-9\-]+)", a["href"])
        if m:
            slug = m.group(1)
            if slug != self_slug and slug not in C.EXCLUDE_SLUGS:
                found.add(slug)
    return sorted(make_record_id(C.SOURCE, s) for s in found)


def _chunk_text(text: str) -> list[str]:
    if estimate_tokens(text) <= C.MAX_CHUNK_TOKENS:
        return [text] if text else []
    pieces, cur = [], ""
    for para in text.split("\n\n"):
        cand = (cur + "\n\n" + para).strip() if cur else para
        if cur and estimate_tokens(cand) > C.MAX_CHUNK_TOKENS:
            pieces.append(cur)
            cur = para
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    return pieces


def _sections_from_page(main, page_url: str, page_slug: str) -> list[dict]:
    out: list[dict] = []
    for sec in main.select(C.SEL_SECTION):
        h2 = sec.select_one(C.SEL_SECTION_HEADING) or sec.find("h2")
        if not h2:
            continue
        heading = _clean(h2.get_text(" ", strip=True))
        if heading.lower().startswith("at a glance"):
            continue
        body_el = sec.select_one(C.SEL_SECTION_BODY) or sec
        body = _body_to_text(body_el) if body_el is not sec else _body_to_text(sec).replace(heading, "", 1).strip()
        if not body:
            continue
        st = classify_section(heading, page_slug)
        out.append({"section_type": st, "heading": heading, "clinical": is_clinical(st),
                    "text": body, "url": page_url})
    for call in main.select(C.SEL_CALLOUT):
        h = call.find(["h2", "h3"])
        heading = _clean(h.get_text(" ", strip=True)) if h else "Callout"
        if h:
            h.extract()
        body = _body_to_text(call)
        if not body:
            continue
        st = classify_section(heading, page_slug)
        if st == "other" and "resource" in heading.lower():
            st = "resources"
        out.append({"section_type": st, "heading": heading, "clinical": is_clinical(st),
                    "text": body, "url": page_url})
    return out


def build_record(slug: str, group: dict, html_by_url: dict[str, str]):
    rid = make_record_id(C.SOURCE, slug)
    parent_url = group["parent_url"]
    page_urls = ([parent_url] if parent_url else []) + group["child_urls"]
    page_urls = [u for u in page_urls if u in html_by_url]

    primary_url = parent_url or (page_urls[0] if page_urls else "")
    name, synonyms, structured_fields = None, [], {}
    last_updated, dates = None, []
    associations: set[str] = set()
    figures: list[dict] = []
    vocab: dict[str, str] = {}
    sections: list[dict] = []

    for url in page_urls:
        soup = BeautifulSoup(html_by_url[url], "lxml")
        main = soup.select_one(C.SEL_MAIN) or soup.find("main")
        if main is None:
            continue
        h1 = main.find("h1")
        page_slug = url.split(C.CANONICAL_PREFIX, 1)[1].split("/")[-1]
        if url == primary_url and h1:
            name = _clean(h1.get_text(" ", strip=True))
            structured_fields = parse_at_a_glance(main) and {"at_a_glance": parse_at_a_glance(main)} or structured_fields
        d = parse_last_updated(soup)
        if d:
            dates.append(d)
        associations.update(extract_associations(main, slug))
        for fig in main.select("figure"):
            img = fig.find("img")
            cap = fig.find("figcaption")
            if img and img.get("src"):
                figures.append({"src": img["src"], "caption": _clean(cap.get_text(" ", strip=True)) if cap else ""})
        sections.extend(_sections_from_page(main, url, page_slug))

    if name is None:
        name = slug.replace("-", " ").title()
    pm = re.search(r"\(([^)]+)\)", name)
    if pm:
        syn = _clean(pm.group(1))
        if syn and syn.lower() != name.lower():
            synonyms.append(syn)
    last_updated = max(dates) if dates else None

    chunks: list[NormalizedChunk] = []
    idx_by_type: dict[str, int] = {}
    description = ""
    for sec in sections:
        st = sec["section_type"]
        for piece in _chunk_text(sec["text"]):
            i = idx_by_type.get(st, 0)
            idx_by_type[st] = i + 1
            chunks.append(NormalizedChunk(
                id=make_chunk_id(rid, st, i), record_id=rid, name=name,
                source=C.SOURCE, source_url=sec["url"], register=C.REGISTER,
                section_type=st, section_heading=sec["heading"], clinical=sec["clinical"],
                text=piece, token_estimate=estimate_tokens(piece),
            ))
        if not description and st == "overview":
            description = sec["text"].split("\n\n")[0][:500]
        vocab.update(harvest_vocab(sec["text"]))

    clinical_text = " ".join(c.text for c in chunks if c.clinical)
    aag_text = " ".join(structured_fields.get("at_a_glance", {}).values())
    sections_present = sorted({c.section_type for c in chunks if c.clinical})

    record = NormalizedRecord(
        id=rid, name=name, slug=slug, source=C.SOURCE, source_url=primary_url,
        register=C.REGISTER, license=C.LICENSE, last_updated=last_updated,
        description=description, synonyms=synonyms, structured_fields=structured_fields,
        sections_present=sections_present,
        modalities=detect_modalities(clinical_text + " " + aag_text),
        associations=sorted(associations), icd10=[], snomed=[],
        raw_meta={"pages": page_urls, "figures": figures, "n_pages": len(page_urls)},
        n_chunks=len(chunks),
    )
    return record, chunks, vocab
