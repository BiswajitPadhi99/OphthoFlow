import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from seg.derive import derive_lesion

def test_lesion_per_type():
    fov = np.ones((100, 100), bool)
    mask = np.zeros((100, 100), np.uint8)
    mask[0:10, 0:10] = 2
    mask[0:5, 60:65] = 2
    mask[90:95, 0:5] = 4
    out = derive_lesion(mask, fov)
    ex = out["metrics"]["exudate"]
    assert ex["present"] is True
    assert ex["count_band"] == "few"
    assert set(ex["regions_involved"]) == {"superior_left", "superior_right"}
    assert abs(ex["area_pct_fov"] - 0.0125) < 1e-6
    assert out["metrics"]["hemorrhage"]["present"] is False
    assert out["metrics"]["drusen"]["present"] is True
    assert out["provenance"]["per_type_pixel_count"]["exudate"] == 125
    assert out["classes"][2] == "exudate"

if __name__ == "__main__":
    test_lesion_per_type()
    print("ALL PASS")
