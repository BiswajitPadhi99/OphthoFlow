import sys, os, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import seg.seg_adapter as A
import registry

def _fake_run(tool, image, out_prefix, device):
    size = 100; m = np.zeros((size, size), np.uint8)
    yy, xx = np.ogrid[:size, :size]; c = size // 2
    m[(yy - c) ** 2 + (xx - c) ** 2 <= 30 ** 2] = 1
    m[(yy - c) ** 2 + (xx - c) ** 2 <= 15 ** 2] = 2
    rgb = np.zeros((size, size, 3), np.uint8); rgb[m > 0] = (150, 100, 80)
    np.save(out_prefix + ".mask.npy", m); np.save(out_prefix + ".rgb.npy", rgb)
    return {"ok": True, "mask_npy": out_prefix + ".mask.npy", "rgb_npy": out_prefix + ".rgb.npy"}

def test_adapter_builds_segoutput(mp):
    mp.setattr(A, "_invoke_subprocess", _fake_run)
    tool = registry.get_tool("cfp_cup_disc_segmentation")
    with tempfile.TemporaryDirectory() as d:
        out = A.run(tool, "/nonexistent.png", device="cpu", scratch_dir=d)
    dd = out.to_dict()
    assert dd["output_type"] == "cup_disc_segmentation"
    assert dd["metrics"]["area_cdr"] is not None
    assert dd["sanity"]["cup_within_disc"] is True
    assert os.path.basename(dd["artifacts"]["overlay_png"]).endswith(".png")

def test_adapter_error_returns_error_output(mp):
    mp.setattr(A, "_invoke_subprocess", lambda *a, **k: {"ok": False, "error": "boom"})
    tool = registry.get_tool("cfp_vessel_segmentation")
    with tempfile.TemporaryDirectory() as d:
        out = A.run(tool, "/x.png", device="cpu", scratch_dir=d)
    assert out.to_dict()["sanity"]["error"] == "boom"

class _MP:
    def setattr(self, obj, name, val): setattr(obj, name, val)

if __name__ == "__main__":
    test_adapter_builds_segoutput(_MP())
    test_adapter_error_returns_error_output(_MP())
    print("ALL PASS")
