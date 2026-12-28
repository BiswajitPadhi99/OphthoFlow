from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx

from . import config as C


def _cache_path(key: str) -> Path:
    return C.CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def api_get(client: httpx.Client, params: dict, cache_key: str | None = None) -> dict:
    if cache_key:
        cp = _cache_path(cache_key)
        if cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))
    q = {"format": "json", "maxlag": C.MAXLAG, **params}
    last = None
    for attempt in range(C.MAX_RETRIES):
        try:
            r = client.get(C.API, params=q, timeout=C.REQUEST_TIMEOUT, follow_redirects=True)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                d = r.json()
                if "error" in d and d["error"].get("code") == "maxlag":
                    time.sleep(5)
                    continue
                if cache_key:
                    cp = _cache_path(cache_key)
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    cp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
                time.sleep(C.RATE_LIMIT_SECONDS)
                return d
            last = f"status={r.status_code}"
        except Exception as e:
            last = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f"API failed for {params.get('page') or params.get('list')}: {last}")


def enumerate_articles(client: httpx.Client) -> list[str]:
    titles: list[str] = []
    cmcontinue = None
    page_i = 0
    while True:
        params = {"action": "query", "list": "categorymembers", "cmtitle": C.CATEGORY,
                  "cmtype": "page", "cmnamespace": 0, "cmlimit": C.CM_LIMIT}
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        d = api_get(client, params, cache_key=f"catmembers:{page_i}:{cmcontinue or 'start'}")
        titles.extend(m["title"] for m in d["query"]["categorymembers"])
        if "continue" in d:
            cmcontinue = d["continue"]["cmcontinue"]
            page_i += 1
        else:
            break
    return titles


def fetch_article(client: httpx.Client, title: str) -> dict:
    d = api_get(client, {"action": "parse", "page": title, "redirects": 1,
                         "prop": "text|wikitext|sections|displaytitle"},
                cache_key=f"parse:{title}")
    return d.get("parse", {})
