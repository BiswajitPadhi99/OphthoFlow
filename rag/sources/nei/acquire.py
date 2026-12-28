from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict
from pathlib import Path

import httpx

from . import config as C


def _cache_path(url: str) -> Path:
    return C.CACHE_DIR / (hashlib.sha1(url.encode()).hexdigest() + ".html")


def fetch(url: str, client: httpx.Client) -> str:
    cp = _cache_path(url)
    if cp.exists():
        return cp.read_text(encoding="utf-8", errors="replace")
    last_exc: Exception | None = None
    for attempt in range(C.MAX_RETRIES):
        try:
            r = client.get(url, follow_redirects=True, timeout=C.REQUEST_TIMEOUT)
            r.raise_for_status()
            html = r.text
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(html, encoding="utf-8")
            time.sleep(C.RATE_LIMIT_SECONDS)
            return html
        except Exception as e:
            last_exc = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to fetch {url}: {last_exc}")


def _sitemap_pages(client: httpx.Client) -> list[str]:
    idx = fetch(C.SITEMAP_INDEX, client)
    pages = re.findall(r"<loc>\s*([^<]+?)\s*</loc>", idx)
    return pages or [C.SITEMAP_INDEX]


def enumerate_condition_urls(client: httpx.Client) -> list[str]:
    urls: set[str] = set()
    for page in _sitemap_pages(client):
        xml = fetch(page, client)
        for loc in re.findall(r"<loc>\s*([^<]+?)\s*</loc>", xml):
            if C.CANONICAL_PREFIX in loc:
                urls.add(loc.split("#")[0].rstrip("/"))
    return sorted(urls)


def group_by_record(urls: list[str]) -> dict[str, dict]:
    groups: dict[str, dict] = defaultdict(lambda: {"parent_url": None, "child_urls": []})
    for u in urls:
        tail = u.split(C.CANONICAL_PREFIX, 1)[1]
        segs = tail.split("/")
        slug = segs[0]
        if slug in C.EXCLUDE_SLUGS:
            continue
        if len(segs) == 1:
            groups[slug]["parent_url"] = u
        else:
            groups[slug]["child_urls"].append(u)
    for g in groups.values():
        g["child_urls"].sort()
    return dict(sorted(groups.items()))
