import sys, json, tempfile; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.audit import TraceWriter

def test_appends_events_in_order():
    sess = tempfile.mkdtemp(); w = TraceWriter(sess)
    w.event("user_turn", text="hi")
    w.event("thought", node="route", text="image_analysis")
    lines = (Path(sess)/"trace.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["type"] == "user_turn"
    assert json.loads(lines[1])["node"] == "route"
    assert "ts" in json.loads(lines[0])

def test_redacts_nothing_but_rejects_secret_key():
    sess = tempfile.mkdtemp(); w = TraceWriter(sess)
    w.event("obs", text="Authorization: Bearer sk-secret")
    body = (Path(sess)/"trace.jsonl").read_text()
    assert "Bearer sk-secret" not in body
    assert "[REDACTED]" in body

def test_scrubs_azure_api_key_header():
    from agent.audit import scrub_text
    out = scrub_text("api-key: 0123456789abcdef0123456789abcdef")
    assert "0123456789abcdef" not in out and "[REDACTED]" in out

if __name__ == "__main__":
    for k,fn in list(dict(globals()).items()):
        if k.startswith("test_"): fn(); print("PASS",k)
    print("ALL PASS")
