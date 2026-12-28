import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import config as C

def test_load_and_select():
    cfg = C.load_config()
    assert cfg["default_model"] == "gpt-4o"
    m = C.model_cfg(cfg, "gpt-5.3")
    assert m["deployment"] == "gpt-5.3-chat"
    assert m["api_version"] == "2024-12-01-preview"

def test_default_model_when_none():
    cfg = C.load_config()
    assert C.model_cfg(cfg, None)["deployment"] == "gpt-4o"

def test_make_session_id_shape():
    import re, getpass
    sid = C.make_session_id("My Demo!")
    assert sid.startswith("My-Demo__")
    assert getpass.getuser() in sid
    assert re.search(r"__\d{8}-\d{6}$", sid)
    assert C.make_session_id("") .startswith("session__")

if __name__ == "__main__":
    for k,fn in list(dict(globals()).items()):
        if k.startswith("test_"): fn(); print("PASS",k)
    print("ALL PASS")
