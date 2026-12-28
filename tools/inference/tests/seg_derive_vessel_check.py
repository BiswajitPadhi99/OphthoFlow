import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from seg.derive import derive_vessel

def test_vessel_density_global_and_quadrant():
    fov = np.zeros((100, 100), bool); fov[:, :] = True
    mask = np.zeros((100, 100), np.uint8)
    mask[0:50, :] = 1
    out = derive_vessel(mask, fov)
    assert abs(out["metrics"]["vessel_density_fov"] - 0.5) < 1e-6
    q = out["metrics"]["vessel_density_by_quadrant"]
    assert abs(q["superior_left"] - 1.0) < 1e-6
    assert abs(q["inferior_left"] - 0.0) < 1e-6
    assert out["sanity"]["vessel_found"] and out["sanity"]["fov_detected"]
    assert out["provenance"]["vessel_pixel_count"] == 5000

if __name__ == "__main__":
    test_vessel_density_global_and_quadrant()
    print("ALL PASS")
