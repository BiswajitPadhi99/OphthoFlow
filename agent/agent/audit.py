from __future__ import annotations
import json, re
from datetime import datetime, timezone
from pathlib import Path

_SECRET = re.compile(r"(Authorization:\s*Bearer\s+\S+|api-key:\s*\S+|Bearer\s+\S+|sk-[A-Za-z0-9]{8,})", re.IGNORECASE)


def scrub_text(s: str) -> str:
    return _SECRET.sub("[REDACTED]", s)


def _scrub(obj):
    if isinstance(obj, str):
        return _SECRET.sub("[REDACTED]", obj)
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


class TraceWriter:
    def __init__(self, session_dir: str):
        self.path = Path(session_dir) / "trace.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, type: str, **data):
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "type": type, **data}
        with self.path.open("a") as f:
            f.write(json.dumps(_scrub(rec)) + "\n")
