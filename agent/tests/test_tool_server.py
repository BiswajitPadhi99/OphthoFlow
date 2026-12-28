import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from backend import tool_server

class _FakeTool:
    def __init__(self, name, modality, otype):
        self.tool_name, self.modality, self.task = name, modality, "t"
        self.description, self.output_type = "desc", otype
        self.output, self.family, self.capability = {"labels": ["a", "b"]}, "probe", "cls"

class _FakeRegistry:
    def list_tools(self, modality=None, task=None, backbone=None):
        tools = [_FakeTool("cfp_x", "CFP", "classification"),
                 _FakeTool("oct_y", "OCT", "regression")]
        return [t for t in tools if modality is None or t.modality == modality]

def setup_module(_=None):
    tool_server.get_registry = lambda: _FakeRegistry()

def test_health():
    c = TestClient(tool_server.app)
    assert c.get("/health").status_code == 200

def test_tools_all():
    c = TestClient(tool_server.app)
    body = c.get("/tools").json()
    names = {t["tool_name"] for t in body}
    assert names == {"cfp_x", "oct_y"}

def test_tools_modality_filter():
    c = TestClient(tool_server.app)
    body = c.get("/tools", params={"modality": "CFP"}).json()
    assert [t["tool_name"] for t in body] == ["cfp_x"]
    assert body[0]["output_type"] == "classification"
    assert body[0]["output"]["labels"] == ["a", "b"]

def _fake_predict_text(image_path, tool_ids, device="cpu", amp=False):
    class O:
        def to_dict(self, include_raw=False):
            return {"tool": tool_ids[0], "output_type": "classification",
                    "pred_label": "no_DR", "confidence": 0.72, "artifacts": None}
    return [O()]

def _fake_predict_image(tmp_artifact):
    def _p(image_path, tool_ids, device="cpu", amp=False):
        class O:
            def to_dict(self, include_raw=False):
                return {"tool": tool_ids[0], "output_type": "cfp2oct_generation",
                        "artifacts": {"image_png": str(tmp_artifact),
                                      "image_npy": str(tmp_artifact)}}
        return [O()]
    return _p

def test_invoke_text(tmp_path_factory=None):
    tool_server.get_engine = lambda: type("E", (), {"predict": staticmethod(_fake_predict_text)})
    c = TestClient(tool_server.app)
    r = c.post("/invoke", json={"tool_name": "cfp_dr_severity_grading",
                                "image_path": "/x.png", "session_dir": "/tmp/sess"}).json()
    assert r["pred_label"] == "no_DR" and r["confidence"] == 0.72

def test_invoke_image_copies_artifact():
    import tempfile, os
    src = Path(tempfile.mkdtemp()) / "gen.png"; src.write_bytes(b"PNGDATA")
    sess = Path(tempfile.mkdtemp())
    tool_server.get_engine = lambda: type("E", (), {"predict": staticmethod(_fake_predict_image(src))})
    c = TestClient(tool_server.app)
    r = c.post("/invoke", json={"tool_name": "cfp2oct_generation",
                                "image_path": "/x.png", "session_dir": str(sess)}).json()
    new_png = r["artifacts"]["image_png"]
    assert str(sess) in new_png and Path(new_png).exists()
    assert Path(new_png).read_bytes() == b"PNGDATA"

def test_invoke_error_is_structured():
    def boom(*a, **k): raise RuntimeError("CUDA OOM")
    tool_server.get_engine = lambda: type("E", (), {"predict": staticmethod(boom)})
    c = TestClient(tool_server.app)
    r = c.post("/invoke", json={"tool_name": "cfp_x", "image_path": "/x.png"})
    assert r.status_code == 200
    assert r.json()["error"] and "OOM" in r.json()["detail"]

if __name__ == "__main__":
    setup_module()
    for k, fn in list(dict(globals()).items()):
        if k.startswith("test_"):
            fn(); print("PASS", k)
    print("ALL PASS")
