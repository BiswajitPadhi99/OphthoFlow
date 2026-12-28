import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent.tools as T


def test_http_invoke_posts_expected():
    calls = {}
    def fake_post(url, json, timeout):
        calls["url"] = url; calls["json"] = json
        class R:
            def json(self_): return {"tool": json["tool_name"], "pred_label": "no_DR"}
            def raise_for_status(self_): pass
        return R()
    T._client_post = fake_post
    out = T.http_invoke("http://t:1", "cfp_dr_severity_grading",
                        image_path="/x.png", session_dir="/s", args={})
    assert out["pred_label"] == "no_DR"
    assert calls["url"].endswith("/invoke") and calls["json"]["image_path"] == "/x.png"


def test_build_tools_image_tool_takes_artifact_id():
    seen = {}
    def invoke_image(*, tool_name, modality, artifact_id):
        seen.update(tool=tool_name, modality=modality, artifact=artifact_id)
        return {"tool": tool_name, "pred_label": "no_DR"}
    defs = [{"tool_name": "cfp_dr_classification", "description": "grade DR", "modality": "CFP"}]
    tools = T.build_tools(defs, invoke_image=invoke_image, rag=lambda q: {"results": []})
    assert [t.name for t in tools] == ["cfp_dr_classification", "search_knowledge_base"]
    dr = tools[0]
    assert list(dr.args_schema.model_fields) == ["artifact_id"]
    res = dr.invoke({"artifact_id": "img_002"})
    assert seen == {"tool": "cfp_dr_classification", "modality": "CFP", "artifact": "img_002"}
    assert "no_DR" in str(res)


def test_build_tools_rag_tool():
    tools = T.build_tools([], invoke_image=lambda **k: {}, rag=lambda q: {"q": q, "results": [1]})
    rag = [t for t in tools if t.name == "search_knowledge_base"][0]
    assert list(rag.args_schema.model_fields) == ["query"]
    assert rag.invoke({"query": "diabetic retinopathy"})["q"] == "diabetic retinopathy"


if __name__ == "__main__":
    for k, fn in list(dict(globals()).items()):
        if k.startswith("test_"): fn(); print("PASS", k)
    print("ALL PASS")
