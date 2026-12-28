import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from backend import rag_server

class _FakeRetriever:
    def retrieve(self, query, intent=None, n_final=10):
        return {"results": [{"text": "DR treatment ...", "score": 0.9}],
                "records": [], "flags": {"low_confidence": False}, "stats": {"n": 1}}

def setup_module(_=None):
    rag_server._retriever = _FakeRetriever()

def test_health():
    c = TestClient(rag_server.app)
    assert c.get("/health").status_code == 200

def test_rag_query():
    c = TestClient(rag_server.app)
    r = c.post("/rag/query", json={"query": "diabetic retinopathy", "n_final": 5}).json()
    assert r["results"][0]["score"] == 0.9
    assert r["flags"]["low_confidence"] is False

if __name__ == "__main__":
    setup_module()
    for k, fn in list(dict(globals()).items()):
        if k.startswith("test_"):
            fn(); print("PASS", k)
    print("ALL PASS")
