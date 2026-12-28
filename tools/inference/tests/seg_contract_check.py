import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from contract import SegOutput

def test_segoutput_to_dict_drops_none_and_raw():
    o = SegOutput(
        tool="cfp_cup_disc_segmentation", modality="CFP",
        task="optic disc / cup segmentation", description="desc",
        output_type="cup_disc_segmentation",
        classes={0: "background", 1: "disc", 2: "cup"},
        metrics={"vertical_cdr": 0.62, "area_cdr": 0.41},
        provenance={"disc_area_px": 100, "cup_area_px": 41},
        sanity={"disc_found": True, "cup_found": True,
                "single_disc_component": True, "cup_within_disc": True},
        artifacts={"mask_npy": "/x.npy", "overlay_png": "/x.png"},
        raw={"big": "array"},
    )
    d = o.to_dict()
    assert d["output_type"] == "cup_disc_segmentation"
    assert d["metrics"]["vertical_cdr"] == 0.62
    assert "raw" not in d
    assert "raw" not in d, "raw must be excluded by default"

def test_segoutput_to_dict_omits_none_fields():
    o = SegOutput(tool="t", modality="CFP", task="x", description="d",
                  output_type="vessel_segmentation",
                  metrics={"vessel_density_fov": 0.1})
    d = o.to_dict()
    assert "metrics" in d
    for k in ("classes", "provenance", "sanity", "artifacts", "raw"):
        assert k not in d, k

if __name__ == "__main__":
    test_segoutput_to_dict_drops_none_and_raw()
    test_segoutput_to_dict_omits_none_fields()
    print("ALL PASS")
