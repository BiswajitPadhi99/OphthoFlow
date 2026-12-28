import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import registry

def test_modality_detection_wired():
    t = registry.get_tool("modality_detection")
    assert t.family == "resnet"
    assert t.in_channels == 3 and t.img_size == 224
    assert t.input_kind == "rgb_imagenet"
    assert t.head["out_dim"] == 5
    assert t.output["labels"] == ["CFP", "OCT", "SLO", "RNFLT", "non_retinal"]
    assert t.output["reject_label"] == "non_retinal"
    assert t.output["reject_threshold"] == 0.8

def test_rnflt_input_kind():
    for name in ("rnflt_glaucoma_classification", "rnflt_sex_classification",
                 "rnflt_race_classification", "rnflt_age_regression"):
        t = registry.get_tool(name)
        assert t.input_kind == "rgb_imagenet", (name, t.input_kind)
        assert t.in_channels == 3 and t.img_size == 224, (name, t.in_channels, t.img_size)

if __name__ == "__main__":
    test_modality_detection_wired(); test_rnflt_input_kind(); print("ALL PASS")
