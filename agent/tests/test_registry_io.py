import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
import sys, json, time, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import registry_io as R

import tempfile
_SCRATCH = Path(tempfile.mkdtemp(prefix="registry_io_test_"))


def _tmp(tmpname):
    p = _SCRATCH / tmpname
    if p.exists(): p.unlink()
    return p

def test_publish_writes_valid_json():
    p = _tmp("ep_pub.json")
    R.publish_endpoint(p, host="h1", port=8901, pid=os.getpid())
    d = json.loads(p.read_text())
    assert d["host"] == "h1" and d["port"] == 8901 and d["pid"] == os.getpid()
    assert d["started_at"] and d["heartbeat_at"]
    assert not list(p.parent.glob(p.name + ".tmp*"))

def test_beat_updates_only_heartbeat():
    p = _tmp("ep_beat.json")
    R.publish_endpoint(p, host="h1", port=8901, pid=os.getpid())
    started = json.loads(p.read_text())["started_at"]
    time.sleep(0.01)
    R.beat(p)
    d = json.loads(p.read_text())
    assert d["started_at"] == started
    assert d["heartbeat_at"] >= started

def test_read_missing_returns_none():
    p = _tmp("ep_missing.json")
    assert R.read_endpoint(p) is None

def test_is_stale():
    fresh = {"heartbeat_at": R._now_iso()}
    assert R.is_stale(fresh, max_age_s=40) is False
    old = {"heartbeat_at": "2000-01-01T00:00:00+00:00"}
    assert R.is_stale(old, max_age_s=40) is True

if __name__ == "__main__":
    for k, fn in list(dict(globals()).items()):
        if k.startswith("test_"):
            fn(); print("PASS", k)
    print("ALL PASS")
