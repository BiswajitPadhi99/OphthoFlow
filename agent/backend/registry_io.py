from __future__ import annotations
import json, os, threading
from datetime import datetime, timezone
from pathlib import Path


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def publish_endpoint(path, host: str, port: int, pid: int) -> dict:
    path = Path(path)
    now = _now_iso()
    d = {"host": host, "port": port, "started_at": now, "heartbeat_at": now, "pid": pid}
    _atomic_write(path, d)
    return d


def beat(path) -> None:
    path = Path(path)
    d = read_endpoint(path)
    if d is None:
        return
    d["heartbeat_at"] = _now_iso()
    _atomic_write(path, d)


def read_endpoint(path):
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_stale(endpoint: dict, max_age_s: float) -> bool:
    try:
        hb = datetime.fromisoformat(endpoint["heartbeat_at"])
    except (KeyError, ValueError):
        return True
    if hb.tzinfo is None:
        hb = hb.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - hb).total_seconds()
    return age > max_age_s


def start_heartbeat(path, interval: float = 20.0) -> threading.Event:
    stop = threading.Event()

    def _loop():
        while not stop.wait(interval):
            beat(path)

    threading.Thread(target=_loop, daemon=True).start()
    return stop
