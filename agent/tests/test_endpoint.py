import sys, json, tempfile; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.endpoint import Endpoints, BackendOffline
from backend import registry_io

def _runtime():
    rt = Path(tempfile.mkdtemp());
    registry_io.publish_endpoint(rt/"tool_backend_endpoint.json", "thost", 8901, 1)
    registry_io.publish_endpoint(rt/"rag_backend_endpoint.json", "rhost", 8902, 2)
    return rt

def test_base_urls():
    e = Endpoints(_runtime())
    assert e.tool_base() == "http://thost:8901"
    assert e.rag_base() == "http://rhost:8902"

def test_missing_is_offline():
    e = Endpoints(Path(tempfile.mkdtemp()))
    try: e.tool_base()
    except BackendOffline: return
    raise AssertionError("missing endpoint must raise BackendOffline")

def test_stale_is_offline():
    rt = _runtime()
    d = json.loads((rt/"tool_backend_endpoint.json").read_text())
    d["heartbeat_at"] = "2000-01-01T00:00:00+00:00"
    (rt/"tool_backend_endpoint.json").write_text(json.dumps(d))
    e = Endpoints(rt, max_age_s=40)
    try: e.tool_base()
    except BackendOffline: return
    raise AssertionError("stale endpoint must raise BackendOffline")

if __name__ == "__main__":
    for k,fn in list(dict(globals()).items()):
        if k.startswith("test_"): fn(); print("PASS",k)
    print("ALL PASS")
