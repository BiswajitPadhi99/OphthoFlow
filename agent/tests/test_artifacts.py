import sys, tempfile, shutil; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.artifacts import ArtifactStore

def _img():
    p = Path(tempfile.mkdtemp())/"in.png"; p.write_bytes(b"PNG1"); return str(p)

def test_ingest_assigns_id_and_copies():
    sess = tempfile.mkdtemp(); s = ArtifactStore(sess)
    aid = s.ingest(_img())
    assert aid == "img_001"
    assert Path(s.get_path(aid)).exists()
    assert str(Path(sess)/"artifacts") in s.get_path(aid)

def test_meta_roundtrip_persists():
    sess = tempfile.mkdtemp()
    s = ArtifactStore(sess); aid = s.ingest(_img())
    s.set_meta(aid, modality="CFP", gradable=False, caveat="ungradable")
    s2 = ArtifactStore(sess)
    m = s2.get_meta(aid)
    assert m["modality"] == "CFP" and m["gradable"] is False and m["caveat"] == "ungradable"

def test_register_output_path():
    sess = tempfile.mkdtemp(); s = ArtifactStore(sess)
    out = Path(sess)/"artifacts"; out.mkdir(parents=True, exist_ok=True)
    f = out/"gen.png"; f.write_bytes(b"X")
    aid = s.register_output(str(f), kind="generated")
    assert aid.startswith("art_") and s.get_meta(aid)["kind"] == "generated"

if __name__ == "__main__":
    for k,fn in list(dict(globals()).items()):
        if k.startswith("test_"): fn(); print("PASS",k)
    print("ALL PASS")
