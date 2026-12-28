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


def _find_template(wt: str, name: str) -> str | None:
    i = wt.lower().find("{{" + name.lower())
    if i < 0:
        return None
    depth, j = 0, i
    while j < len(wt) - 1:
        two = wt[j:j + 2]
        if two == "{{":
            depth += 1; j += 2; continue
        if two == "}}":
            depth -= 1; j += 2
            if depth == 0:
                return wt[i:j]
            continue
        j += 1
    return None


def _split_pipes(s: str) -> list[str]:
    parts, depth, cur, i = [], 0, "", 0
    while i < len(s):
        two = s[i:i + 2]
        if two in ("{{", "[["):
            depth += 1; cur += two; i += 2; continue
        if two in ("}}", "]]"):
            depth -= 1; cur += two; i += 2; continue
        if s[i] == "|" and depth == 0:
            parts.append(cur); cur = ""; i += 1; continue
        cur += s[i]; i += 1
    parts.append(cur)
    return parts


def _template_params(wt: str, name: str) -> dict[str, str]:
    block = _find_template(wt, name)
    if not block:
        return {}
    inner = block[2:-2]
    out = {}
    for part in _split_pipes(inner)[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_TAG_RE = re.compile(r"<[^>]+>")
_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.S)
_TPL_RE = re.compile(r"\{\{[^{}]*\}\}")


def _clean_wikivalue(v: str) -> str:
    v = _REF_RE.sub("", v)
    v = _LINK_RE.sub(r"\1", v)
    v = _TPL_RE.sub("", v)
    v = _TAG_RE.sub(" ", v)
    return _clean(v.replace("'''", "").replace("''", ""))


def classify_section(heading: str) -> str | None:
    x = heading.lower().strip()
    if any(k in x for k in C.DROP_SECTION_KEYS) and "resource" not in x:
        return None
    if "differential" in x:
        return "differential"
    if any(k in x for k in ("complication", "adverse reaction", "adverse effect",
                            "adverse event", "side effect")):
        return "complications"
    if "prognosis" in x or "outcome" in x or "natural history" in x:
        return "prognosis"
    if "prevention" in x or "prophylaxis" in x:
        return "prevention"
    if "risk factor" in x or x == "risk factors" or x == "risk":
        return "risk"
    if "etiolog" in x or "aetiolog" in x or "pathogen" in x or "cause" in x:
        return "causes"
    if "pathophysiolog" in x or "pathology" in x or "mechanism" in x:
        return "pathophysiology"
    if any(k in x for k in ("sign", "physical exam", "examination", "fundus",
                            "slit lamp", "ophthalmoscop", "imaging", "appearance",
                            "clinical features", "clinical presentation")):
        return "findings"
    if "symptom" in x:
        return "symptoms"
    if any(k in x for k in ("diagnos", "history", "work-up", "workup", "laboratory",
                            "lab test", "biopsy", "diagnostic", "testing", "investigation")):
        return "diagnosis"
    if any(k in x for k in ("treatment", "therap", "management", "medical", "surger",
                            "surgical", "procedure", "technique", "laser", "injection",
                            "medication", "dosage", "follow-up", "follow up", "intervention")):
        return "treatment"
    if any(k in x for k in ("clinical trial", "trial", "stud", "research", "future direction")):
        return "research"
    if any(k in x for k in ("overview", "introduction", "disease entity", "background",
                            "definition", "description", "epidemiolog", "incidence", "prevalence")):
        return "overview"
    if any(k in x for k in ("additional resource", "resources", "external link", "see also")):
        return "resources"
    return "other"


_DROP_SELECTORS = [
    "sup.reference", "span.mw-editsection", "div.toc", "#toc", ".toc",
    "ol.references", ".reference", "style", "figure", ".thumb", ".gallery",
    "table.infobox", "table.navbox", ".metadata", "link", ".mw-empty-elt",
    ".mw-jump-link", ".noprint",
]
_KEEP_TAGS = {"p", "ul", "ol", "dl", "blockquote", "pre", "table"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


def _section_text(nodes) -> str:
    parts = []
    for n in nodes:
        name = getattr(n, "name", None)
        if name not in _KEEP_TAGS:
            continue
        if name == "table":
            cls = " ".join(n.get("class", []))
            if any(b in cls for b in ("infobox", "navbox", "metadata", "toc")):
                continue
        parts.append(str(n))
    return _clean(md("".join(parts), heading_style="ATX", strip=["a", "img"]))


def _walk_sections(root) -> list[dict]:
    out, cur = [], {"level": 0, "heading": "(lead)", "nodes": []}
    for el in root.find_all(recursive=False):
        if getattr(el, "name", None) in _HEADING_TAGS:
            out.append(cur)
            hl = el.select_one("span.mw-headline")
            heading = _clean((hl or el).get_text(" ", strip=True))
            cur = {"level": int(el.name[1]), "heading": heading, "nodes": []}
        else:
            cur["nodes"].append(el)
    out.append(cur)
    for s in out:
        s["text"] = _section_text(s["nodes"])
    return out


def _typed_sections(walked: list[dict]) -> list[dict]:
    typed, stack = [], []
    for s in walked:
        lvl = s["level"]
        own = "overview" if lvl == 0 else classify_section(s["heading"])
        if own is None:
            continue
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        rtype = own
        if own == "other":
            for _, t in reversed(stack):
                if t not in ("other", "resources"):
                    rtype = t
                    break
        stack.append((lvl, rtype))
        if s["text"]:
            typed.append({"section_type": rtype, "heading": s["heading"],
                          "clinical": is_clinical(rtype), "text": s["text"]})
    return typed


def _chunk_text(text: str) -> list[str]:
    if estimate_tokens(text) <= C.MAX_CHUNK_TOKENS:
        return [text] if text else []
    pieces, cur = [], ""
    for para in text.split("\n\n"):
        cand = (cur + "\n\n" + para).strip() if cur else para
        if cur and estimate_tokens(cand) > C.MAX_CHUNK_TOKENS:
            pieces.append(cur); cur = para
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    return pieces


_DATE_FORMATS = ("%B %d, %Y", "%b %d, %Y", "%B %Y", "%Y")


def _parse_date(s: str) -> str | None:
    s = _clean_wikivalue(s)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _extract_icd(wt: str, ver: str) -> list[str]:
    out = []
    for m in re.finditer(r"\{\{ICD" + ver + r"\b\|([^}]*)\}\}", wt):
        args = [a.strip() for a in m.group(1).split("|") if a.strip()]
        if not args:
            continue
        if ver == "9":
            out.append(args[0])
        else:
            letter, rest = args[0], args[1:]
            code = letter if not rest else (
                letter + rest[0] if len(rest) == 1 else letter + rest[0] + "." + "".join(rest[1:]))
            out.append(code)
    return out


def _associations(root, self_slug: str) -> list[str]:
    found = set()
    for a in root.find_all("a", href=True):
        href = a["href"]
        if not href.startswith("/") or href.startswith("/w/") or ":" in href or "#" in href:
            continue
        title = href.lstrip("/").replace("_", " ")
        slug = slugify(title)
        if slug and slug != self_slug:
            found.add(slug)
    return sorted(make_record_id(C.SOURCE, s) for s in list(found))[:60]


def build_record(title: str, parse: dict):
    slug = slugify(title)
    rid = make_record_id(C.SOURCE, slug)
    source_url = f"{C.BASE_URL}/{title.replace(' ', '_')}"
    html = parse.get("text", {}).get("*", "")
    wt = parse.get("wikitext", {}).get("*", "")
    display = parse.get("displaytitle", title)
    name = _clean(_TAG_RE.sub("", display)) or title

    soup = BeautifulSoup(html, "lxml")
    root = soup.select_one(".mw-parser-output") or soup.body or soup
    for sel in _DROP_SELECTORS:
        for el in root.select(sel):
            el.decompose()

    art = _template_params(wt, "Article")
    ib = _template_params(wt, "Infobox disease")
    description = _clean_wikivalue(art.get("meta description", ""))[:600]
    last_updated = _parse_date(art.get("date reviewed", "")) if art.get("date reviewed") else None
    subspecialty = _clean_wikivalue(art.get("category", ""))
    icd10 = _extract_icd(wt, "10")
    external_ids = {}
    icd9 = _extract_icd(wt, "9")
    if icd9:
        external_ids["icd9"] = ", ".join(icd9)
    for k_src, k_dst in (("omim", "omim"), ("meshid", "mesh"),
                         ("medlineplus", "medlineplus"), ("diseasesdb", "diseasesdb")):
        val = _clean_wikivalue(ib.get(k_src, ""))
        if val:
            external_ids[k_dst] = val
    structured_fields = {}
    if external_ids:
        structured_fields["external_ids"] = external_ids
    if subspecialty:
        structured_fields["subspecialty"] = subspecialty
    if art.get("article status"):
        structured_fields["article_status"] = _clean_wikivalue(art["article status"])

    sections = _typed_sections(_walk_sections(root))
    chunks, idx_by_type = [], {}
    for sec in sections:
        st = sec["section_type"]
        for piece in _chunk_text(sec["text"]):
            i = idx_by_type.get(st, 0)
            idx_by_type[st] = i + 1
            chunks.append(NormalizedChunk(
                id=make_chunk_id(rid, st, i), record_id=rid, name=name,
                source=C.SOURCE, source_url=source_url, register=C.REGISTER,
                section_type=st, section_heading=sec["heading"], clinical=sec["clinical"],
                text=piece, token_estimate=estimate_tokens(piece),
            ))
    if not description:
        ov = next((s["text"] for s in sections if s["section_type"] == "overview"), "")
        description = ov.split("\n\n")[0][:600]

    clinical_text = " ".join(c.text for c in chunks if c.clinical)
    sections_present = sorted({c.section_type for c in chunks if c.clinical})

    record = NormalizedRecord(
        id=rid, name=name, slug=slug, source=C.SOURCE, source_url=source_url,
        register=C.REGISTER, license=C.LICENSE, last_updated=last_updated,
        description=description, synonyms=[], structured_fields=structured_fields,
        sections_present=sections_present, modalities=detect_modalities(clinical_text),
        associations=_associations(root, slug), icd10=icd10, snomed=[],
        raw_meta={"subspecialty": subspecialty, "n_sections": len(sections)},
        n_chunks=len(chunks),
    )
    return record, chunks, {}
