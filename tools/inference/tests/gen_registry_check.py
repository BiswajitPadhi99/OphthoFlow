import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import registry

def test_gen_tools_listed():
    names = {t.tool_name for t in registry.list_tools()}
    for n in ["cfp2oct_generation", "oct2cfp_generation", "oct2slo_generation",
              "slo2oct_generation", "oct2rnflt_generation"]:
        assert n in names, f"missing {n}"

def test_gen_tool_fields():
    t = registry.get_tool("cfp2oct_generation")
    assert t.family == "gan"
    assert t.direction == "AtoB"
    assert t.run_tag == "cfp2oct_p2p_v1"
    assert t.output["type"] == "cfp2oct_generation"
    assert t.output["target_modality"] == "OCT"
    assert t.env.endswith("ophthoflow/bin/python")

def test_probe_and_seg_intact():
    assert registry.get_tool("cfp_glaucoma_classification").family == "probe"
    assert registry.get_tool("cfp_cup_disc_segmentation").family == "seg"

if __name__ == "__main__":
    test_gen_tools_listed(); test_gen_tool_fields(); test_probe_and_seg_intact()
    print("ALL PASS")
