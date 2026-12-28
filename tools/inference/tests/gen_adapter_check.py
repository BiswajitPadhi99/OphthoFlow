import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import gen.gen_adapter as A
import registry

def _fake(tool, image_path, out_prefix, device):
    g = np.random.RandomState(1).rand(3, 64, 64).astype(np.float32) * 2 - 1
    np.save(out_prefix + ".img.npy", g)
    return {"ok": True, "img_npy": out_prefix + ".img.npy"}

def test_adapter_builds_genoutput(mp):
    mp.setattr(A, "_invoke_subprocess", _fake)
    t = registry.get_tool("cfp2oct_generation")
    with tempfile.TemporaryDirectory() as d:
        out = A.run(t, "/nonexistent.png", device="cpu", scratch_dir=d)
    dd = out.to_dict()
    assert dd["output_type"] == "cfp2oct_generation"
    assert dd["target_modality"] == "OCT"
    assert dd["sanity"]["ok"] is True
    assert dd["artifacts"]["image_png"].endswith(".png")
    assert dd["artifacts"]["image_npy"].endswith(".npy")
    assert os.path.exists(dd["artifacts"]["image_png"])

def test_adapter_error(mp):
    mp.setattr(A, "_invoke_subprocess", lambda *a, **k: {"ok": False, "error": "boom"})
    t = registry.get_tool("oct2cfp_generation")
    with tempfile.TemporaryDirectory() as d:
        out = A.run(t, "/x.png", device="cpu", scratch_dir=d)
    assert out.to_dict()["sanity"]["error"] == "boom"

class _MP:
    def setattr(self, o, n, v): setattr(o, n, v)

if __name__ == "__main__":
    test_adapter_builds_genoutput(_MP()); test_adapter_error(_MP()); print("ALL PASS")
