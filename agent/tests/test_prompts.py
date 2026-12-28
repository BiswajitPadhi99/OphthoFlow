import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.prompts import SYSTEM_PROMPT


def test_system_prompt_loaded():
    assert SYSTEM_PROMPT and "OphthoFlow" in SYSTEM_PROMPT
    assert "decision-support" in SYSTEM_PROMPT.lower()
    assert "never see image pixels" in SYSTEM_PROMPT.lower()
    assert "verify" in SYSTEM_PROMPT.lower() and "caveat" in SYSTEM_PROMPT.lower()
    assert "reuse" in SYSTEM_PROMPT.lower() and "ground" in SYSTEM_PROMPT.lower()


def test_prepare_seeds_system_prompt_on_first_turn():
    from tests.helpers import FakeLLM, FakeCtx
    from agent import nodes
    out = nodes.prepare(state={"session_dir": tempfile.mkdtemp(), "user_text": "hi",
                               "_attachments": []}, ctx=FakeCtx(FakeLLM([])))
    sysmsgs = [m for m in out["messages"] if getattr(m, "type", "") == "system"]
    assert sysmsgs and "OphthoFlow" in sysmsgs[0].content
    assert "decision-support" in sysmsgs[0].content.lower()


if __name__ == "__main__":
    for k, fn in list(dict(globals()).items()):
        if k.startswith("test_"):
            fn(); print("PASS", k)
    print("ALL PASS")
