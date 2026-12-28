import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from contract import GenerationOutput

def test_genoutput_to_dict():
    o = GenerationOutput(
        tool="cfp2oct_generation", modality="CFP", task="generation (CFP->OCT)",
        description="d", output_type="cfp2oct_generation", target_modality="OCT",
        provenance={"run_tag": "cfp2oct_p2p_v1", "epoch": 20, "direction": "AtoB"},
        sanity={"ok": True, "finite": True, "not_blank": True, "non_constant": True},
        artifacts={"image_png": "/x.png", "image_npy": "/x.npy"}, raw="big")
    d = o.to_dict()
    assert d["output_type"] == "cfp2oct_generation"
    assert d["target_modality"] == "OCT"
    assert d["sanity"]["ok"] is True
    assert "raw" not in d
    assert "metrics" not in d

def test_genoutput_omits_none():
    o = GenerationOutput(tool="t", modality="OCT", task="x", description="d",
                         output_type="oct2cfp_generation", target_modality="CFP")
    d = o.to_dict()
    for k in ("provenance", "sanity", "artifacts", "raw"):
        assert k not in d, k

if __name__ == "__main__":
    test_genoutput_to_dict(); test_genoutput_omits_none(); print("ALL PASS")
