import sys, tempfile, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tests.helpers import FakeLLM, FakeCtx, ai, tool_call
from agent.graph import build_graph


def _img():
    p = pathlib.Path(tempfile.mkdtemp()) / "in.png"; p.write_bytes(b"PNGDATA"); return str(p)


def _state(sess, text, attachments=()):
    return {"session_id": "g", "session_dir": sess, "user_text": text,
            "input_artifacts": [], "user_modality": None,
            "_attachments": list(attachments), "messages": []}


_CFP_DR = {"CFP": [{"tool_name": "cfp_dr_classification", "description": "DR", "modality": "CFP"}]}


def test_gate_boundary_no_image_bytes_reach_the_thread():
    llm = FakeLLM([ai(content="run DR", tool_calls=[tool_call("cfp_dr_classification", {"artifact_id": "img_001"})]),
                   ai(content="No DR.")])
    ctx = FakeCtx(llm, tool_defs=_CFP_DR)
    app = build_graph(ctx); sess = tempfile.mkdtemp(); cfg = {"configurable": {"thread_id": "g1"}}
    app.invoke(_state(sess, "any DR?", [_img()]), config=cfg)
    snap = app.get_state(cfg)
    blob = " ".join(str(m.content) for m in snap.values["messages"])
    assert "PNG" not in blob and "base64" not in blob.lower()
    assert snap.values["answer"] == "No DR."


def test_gate_modality_filtered_tools_only():
    ctx = FakeCtx(FakeLLM([ai(content="done")]), tool_defs=_CFP_DR)
    app = build_graph(ctx); sess = tempfile.mkdtemp(); cfg = {"configurable": {"thread_id": "g2"}}
    app.invoke(_state(sess, "hi", [_img()]), config=cfg)
    assert {t.name for t in ctx.llm.bound_tools} == {"cfp_dr_classification", "search_knowledge_base"}


def test_gate_audit_trace_has_no_secrets():
    llm = FakeLLM([ai(content="search", tool_calls=[tool_call("search_knowledge_base", {"query": "x"})]),
                   ai(content="answer")])
    ctx = FakeCtx(llm, tool_defs=_CFP_DR)
    app = build_graph(ctx); sess = tempfile.mkdtemp(); cfg = {"configurable": {"thread_id": "g3"}}
    app.invoke(_state(sess, "hi", [_img()]), config=cfg)
    raw = (pathlib.Path(sess) / "trace.jsonl").read_text()
    import re
    assert not re.search(r"Bearer |sk-[A-Za-z0-9]{8}|api-key:", raw, re.IGNORECASE)
    types = {json.loads(l)["type"] for l in raw.splitlines() if l.strip()}
    assert {"user_turn", "modality_detect", "quality_gate", "rag", "synthesize"} <= types


def test_gate_multiturn_thread_persists_for_reuse():
    llm = FakeLLM([
        ai(content="run DR", tool_calls=[tool_call("cfp_dr_classification", {"artifact_id": "img_001"})]),
        ai(content="No DR (img_001)."),
        ai(content="As I said, no DR — reusing the earlier img_001 result."),
    ])
    ctx = FakeCtx(llm, tool_defs=_CFP_DR)
    app = build_graph(ctx); sess = tempfile.mkdtemp(); cfg = {"configurable": {"thread_id": "g4"}}
    app.invoke(_state(sess, "any DR?", [_img()]), config=cfg)
    out = app.invoke(_state(sess, "remind me the DR result?"), config=cfg)
    assert out["answer"].startswith("As I said")
    blob = " ".join(str(m.content) for m in app.get_state(cfg).values["messages"])
    assert "negative" in blob or "cfp_dr_classification" in blob


if __name__ == "__main__":
    for k, fn in list(dict(globals()).items()):
        if k.startswith("test_"):
            fn(); print("PASS", k)
    print("ALL PASS")
