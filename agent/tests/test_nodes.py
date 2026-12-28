import sys, tempfile, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from langchain_core.messages import HumanMessage
from tests.helpers import FakeLLM, FakeCtx, ai, tool_call
from agent import nodes
from agent.artifacts import ArtifactStore


def _img():
    p = pathlib.Path(tempfile.mkdtemp()) / "in.png"; p.write_bytes(b"PNG-bytes"); return str(p)


def test_prepare_ingests_detects_quality_and_builds_text_only_message():
    sess = tempfile.mkdtemp()
    out = nodes.prepare(state={"session_dir": sess, "user_text": "any disease?",
                               "_attachments": [_img()]}, ctx=FakeCtx(FakeLLM([])))
    assert out["input_artifacts"] == ["img_001"]
    meta = ArtifactStore(sess).get_meta("img_001")
    assert meta["modality"] == "CFP" and meta["gradable"] is True
    msgs = out["messages"]
    assert msgs[0].type == "system"
    human = msgs[-1]
    assert "img_001" in human.content and "CFP" in human.content
    assert "PNG" not in human.content


def test_prepare_followup_lists_prior_artifacts_and_does_not_reseed_system():
    sess = tempfile.mkdtemp(); ctx = FakeCtx(FakeLLM([]))
    nodes.prepare(state={"session_dir": sess, "user_text": "first", "_attachments": [_img()]}, ctx=ctx)
    out = nodes.prepare(state={"session_dir": sess, "user_text": "and now?", "_attachments": [],
                               "messages": [ai(content="prior turn")]}, ctx=ctx)
    assert out["input_artifacts"] == []
    human = out["messages"][-1]
    assert "img_001" in human.content
    assert not any(getattr(m, "type", "") == "system" for m in out["messages"])


def test_prepare_ungradable_image_carries_caveat():
    sess = tempfile.mkdtemp()
    ctx = FakeCtx(FakeLLM([]), invoke=lambda **k: (
        {"pred_label": "CFP", "confidence": 0.9} if k["tool_name"] == "modality_detection"
        else {"labels": ["good_quality", "bad_quality"], "probs": [0.10, 0.90]}))
    out = nodes.prepare(state={"session_dir": sess, "user_text": "x", "_attachments": [_img()]}, ctx=ctx)
    assert ArtifactStore(sess).get_meta("img_001")["gradable"] is False
    assert "UNGRADABLE" in out["messages"][-1].content


def test_prepare_non_retinal_image_is_refused_not_called_uncertain():
    sess = tempfile.mkdtemp()
    ctx = FakeCtx(FakeLLM([]), invoke=lambda **k: (
        {"pred_label": "non_retinal", "confidence": 0.93,
         "labels": ["CFP", "OCT", "SLO", "RNFLT", "non_retinal"],
         "probs": [0.02, 0.02, 0.02, 0.01, 0.93]}
        if k["tool_name"] == "modality_detection"
        else {"labels": ["good_quality", "bad_quality"], "probs": [0.99, 0.01]}))
    out = nodes.prepare(state={"session_dir": sess, "user_text": "x", "_attachments": [_img()]}, ctx=ctx)
    msg = out["messages"][-1].content
    assert "NOT A RETINAL IMAGE" in msg
    assert "UNCERTAIN" not in msg
    ev = [e for e in _trace(sess) if e["type"] == "modality_detect"][0]
    assert ev["pred"] == "NON_RETINAL" and abs(ev["p_reject"] - 0.93) < 1e-9


def _trace(sess):
    return [json.loads(l) for l in (pathlib.Path(sess) / "trace.jsonl").read_text().splitlines() if l.strip()]


def _cfp_session():
    sess = tempfile.mkdtemp(); store = ArtifactStore(sess)
    aid = store.ingest(_img()); store.set_meta(aid, modality="CFP", gradable=True, caveat=None)
    return sess, aid


def test_agent_calls_tools_then_answers_and_binds_modality_subset():
    sess, aid = _cfp_session()
    defs = {"CFP": [{"tool_name": "cfp_dr_classification", "description": "DR", "modality": "CFP"}]}
    llm = FakeLLM([ai(content="checking DR", tool_calls=[tool_call("cfp_dr_classification", {"artifact_id": aid})]),
                   ai(content="No DR found.")])
    ctx = FakeCtx(llm, tool_defs=defs)
    out = nodes.agent(state={"session_dir": sess, "input_artifacts": [aid],
                             "messages": [HumanMessage(content="any DR?")]}, ctx=ctx)
    assert out["answer"] == "No DR found." and "rag_done" not in out
    types = [e["type"] for e in _trace(sess)]
    assert "tool_result" in types and "synthesize" in types
    assert {t.name for t in ctx.llm.bound_tools} == {"cfp_dr_classification", "search_knowledge_base"}


def test_agent_rag_is_model_decided_not_forced():
    sess, aid = _cfp_session()
    llm = FakeLLM([ai(content="From the findings already here, no DR.")])
    ctx = FakeCtx(llm, tool_defs={"CFP": []})
    nodes.agent(state={"session_dir": sess, "input_artifacts": [aid],
                       "messages": [HumanMessage(content="any DR?")]}, ctx=ctx)
    assert "rag" not in [e["type"] for e in _trace(sess)]


def test_agent_returns_only_new_messages_for_the_reducer():
    sess, aid = _cfp_session()
    ctx = FakeCtx(FakeLLM([ai(content="Final answer.")]), tool_defs={"CFP": []})
    prior = [HumanMessage(content="any DR?")]
    out = nodes.agent(state={"session_dir": sess, "input_artifacts": [aid], "messages": prior}, ctx=ctx)
    assert prior[0] not in out["messages"]
    assert out["messages"][-1].content == "Final answer."


def test_agent_logs_plan_event_when_enabled():
    sess, aid = _cfp_session()
    defs = {"CFP": [{"tool_name": "cfp_dr_classification", "description": "DR", "modality": "CFP"}]}
    llm = FakeLLM([ai(content="Plan: I will run cfp_dr_classification to check for diabetic retinopathy."),
                   ai(content="", tool_calls=[tool_call("cfp_dr_classification", {"artifact_id": aid})]),
                   ai(content="No DR.")])
    ctx = FakeCtx(llm, tool_defs=defs,
                  cfg={"max_tool_steps": 6, "sequential_tools": False,
                       "planner_reasoning": True, "refine_checkpoint": False})
    nodes.agent(state={"session_dir": sess, "input_artifacts": [aid],
                       "messages": [HumanMessage(content="any DR?")]}, ctx=ctx)
    tr = _trace(sess); types = [e["type"] for e in tr]
    plan = [e for e in tr if e["type"] == "plan"]
    assert plan and "cfp_dr_classification" in plan[0]["text"]
    assert types.index("plan") < types.index("tool_result")


def test_agent_refine_checkpoint_prompts_one_followup_tool():
    sess, aid = _cfp_session()
    defs = {"CFP": [{"tool_name": "cfp_dr_classification", "description": "screen DR", "modality": "CFP"},
                    {"tool_name": "cfp_dr_severity_grading", "description": "grade DR", "modality": "CFP"}]}
    llm = FakeLLM([ai(content="screen", tool_calls=[tool_call("cfp_dr_classification", {"artifact_id": aid})]),
                   ai(content="DR positive — I'll answer now."),
                   ai(content="grading", tool_calls=[tool_call("cfp_dr_severity_grading", {"artifact_id": aid})]),
                   ai(content="Moderate NPDR.")])
    ctx = FakeCtx(llm, tool_defs=defs,
                  cfg={"max_tool_steps": 8, "sequential_tools": False,
                       "planner_reasoning": False, "refine_checkpoint": True})
    out = nodes.agent(state={"session_dir": sess, "input_artifacts": [aid],
                             "messages": [HumanMessage(content="grade DR")]}, ctx=ctx)
    assert out["answer"] == "Moderate NPDR."
    tr = _trace(sess)
    assert "refine_check" in [e["type"] for e in tr]
    assert [e.get("tool") for e in tr if e["type"] == "tool_result"] == \
        ["cfp_dr_classification", "cfp_dr_severity_grading"]


def test_agent_refine_checkpoint_skipped_when_no_tool_used():
    sess, aid = _cfp_session()
    ctx = FakeCtx(FakeLLM([ai(content="From the findings already here, no DR.")]), tool_defs={"CFP": []},
                  cfg={"max_tool_steps": 8, "sequential_tools": False,
                       "planner_reasoning": False, "refine_checkpoint": True})
    nodes.agent(state={"session_dir": sess, "input_artifacts": [aid],
                       "messages": [HumanMessage(content="any DR?")]}, ctx=ctx)
    assert "refine_check" not in [e["type"] for e in _trace(sess)]


def test_agent_checkpoint_nudges_rag_grounding_when_kb_unused():
    sess, aid = _cfp_session()
    defs = {"CFP": [{"tool_name": "cfp_dr_classification", "description": "DR", "modality": "CFP"}]}
    llm = FakeLLM([ai(content="screen", tool_calls=[tool_call("cfp_dr_classification", {"artifact_id": aid})]),
                   ai(content="answer attempt"), ai(content="final answer")])
    ctx = FakeCtx(llm, tool_defs=defs,
                  cfg={"max_tool_steps": 8, "sequential_tools": False,
                       "planner_reasoning": False, "refine_checkpoint": True})
    nodes.agent(state={"session_dir": sess, "input_artifacts": [aid],
                       "messages": [HumanMessage(content="any DR?")]}, ctx=ctx)
    nudge = " ".join(getattr(m, "content", "") for m in ctx.llm.last_messages)
    assert "search_knowledge_base" in nudge and "ground" in nudge.lower()
    assert [e for e in _trace(sess) if e["type"] == "refine_check"][0]["grounded"] is False


def test_agent_checkpoint_no_grounding_nudge_when_kb_already_searched():
    sess, aid = _cfp_session()
    defs = {"CFP": [{"tool_name": "cfp_dr_classification", "description": "DR", "modality": "CFP"}]}
    llm = FakeLLM([ai(content="", tool_calls=[tool_call("search_knowledge_base", {"query": "DR"})]),
                   ai(content="answer attempt"), ai(content="final")])
    ctx = FakeCtx(llm, tool_defs=defs,
                  cfg={"max_tool_steps": 8, "sequential_tools": False,
                       "planner_reasoning": False, "refine_checkpoint": True})
    nodes.agent(state={"session_dir": sess, "input_artifacts": [aid],
                       "messages": [HumanMessage(content="x")]}, ctx=ctx)
    assert [e for e in _trace(sess) if e["type"] == "refine_check"][0]["grounded"] is True


def test_agent_rejects_wrong_modality_artifact():
    sess, aid = _cfp_session()
    store = ArtifactStore(sess); oct_id = store.ingest(_img()); store.set_meta(oct_id, modality="OCT")
    defs = {"CFP": [{"tool_name": "cfp_dr_classification", "description": "DR", "modality": "CFP"}]}
    llm = FakeLLM([ai(content="oops", tool_calls=[tool_call("cfp_dr_classification", {"artifact_id": oct_id})]),
                   ai(content="done")])
    ctx = FakeCtx(llm, tool_defs=defs)
    nodes.agent(state={"session_dir": sess, "input_artifacts": [aid, oct_id],
                       "messages": [HumanMessage(content="grade DR")]}, ctx=ctx)
    res = [e for e in _trace(sess) if e["type"] == "tool_result" and e.get("tool") == "cfp_dr_classification"][0]
    assert "not a CFP image" in res["result"] or "OCT" in res["result"]


if __name__ == "__main__":
    for k, fn in list(dict(globals()).items()):
        if k.startswith("test_"):
            fn(); print("PASS", k)
    print("ALL PASS")
