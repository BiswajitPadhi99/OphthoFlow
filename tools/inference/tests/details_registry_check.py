import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import registry

def test_details_attr_exists():
    for n in ["cfp_glaucoma_classification", "cfp_cup_disc_segmentation",
              "cfp2oct_generation", "rnflt_glaucoma_classification"]:
        t = registry.get_tool(n)
        assert hasattr(t, "details")

def test_describe_helper():
    d = registry.describe("cfp_glaucoma_classification")
    assert set(d) >= {"tool_name", "modality", "task", "output_type", "details"}
    assert d["tool_name"] == "cfp_glaucoma_classification"

if __name__ == "__main__":
    test_details_attr_exists(); test_describe_helper(); print("ALL PASS")
