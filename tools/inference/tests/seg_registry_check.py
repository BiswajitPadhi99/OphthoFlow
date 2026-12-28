import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import registry

def test_seg_tools_listed():
    names = {t.tool_name for t in registry.list_tools()}
    for n in ["cfp_cup_disc_segmentation", "cfp_vessel_segmentation",
              "cfp_dr_lesion_segmentation", "slo_od_oc_segmentation"]:
        assert n in names, f"missing {n}"

def test_seg_tool_fields():
    t = registry.get_tool("cfp_cup_disc_segmentation")
    assert t.family == "seg"
    assert t.seg_task == "od_oc"
    assert t.output["type"] == "cup_disc_segmentation"
    assert t.env.endswith("ophthoflow/bin/python")

def test_probe_tools_still_work():
    t = registry.get_tool("cfp_glaucoma_classification")
    assert t.family == "probe"
    assert t.pool in ("cls", "cls_patch")

def test_filter_by_modality_includes_seg():
    slo = {t.tool_name for t in registry.list_tools(modality="SLO")}
    assert "slo_od_oc_segmentation" in slo

if __name__ == "__main__":
    test_seg_tools_listed(); test_seg_tool_fields()
    test_probe_tools_still_work(); test_filter_by_modality_includes_seg()
    print("ALL PASS")
