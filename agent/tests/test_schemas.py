import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.schemas import InvokeRequest, RagQueryRequest, EndpointInfo

def test_invoke_defaults():
    r = InvokeRequest(tool_name="cfp_dr_severity_grading")
    assert r.tool_name == "cfp_dr_severity_grading"
    assert r.args == {}
    assert r.image_path is None
    assert r.session_dir is None

def test_invoke_requires_tool_name():
    try:
        InvokeRequest()
    except Exception:
        return
    raise AssertionError("InvokeRequest must require tool_name")

def test_rag_defaults():
    q = RagQueryRequest(query="diabetic retinopathy")
    assert q.query == "diabetic retinopathy"
    assert q.intent is None
    assert q.n_final == 10

def test_endpoint_info_roundtrip():
    e = EndpointInfo(host="<host>", port=8901,
                     started_at="t0", heartbeat_at="t1", pid=123)
    assert e.model_dump()["port"] == 8901

if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print("ALL PASS")
