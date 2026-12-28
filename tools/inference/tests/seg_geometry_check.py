import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from seg.geometry import largest_component, n_components, vertical_extent, centroid, quadrant_masks

def test_largest_component_drops_specks():
    m = np.zeros((10, 10), bool)
    m[2:6, 2:6] = True
    m[0, 0] = True
    lc = largest_component(m)
    assert lc.sum() == 16
    assert lc[0, 0] == False

def test_n_components():
    m = np.zeros((10, 10), bool)
    m[0:2, 0:2] = True
    m[7:9, 7:9] = True
    assert n_components(m) == 2

def test_vertical_extent():
    m = np.zeros((10, 10), bool)
    m[2:7, 3:4] = True
    assert vertical_extent(m) == 5

def test_centroid():
    m = np.zeros((10, 10), bool)
    m[4:6, 4:6] = True
    cy, cx = centroid(m)
    assert abs(cy - 4.5) < 1e-9 and abs(cx - 4.5) < 1e-9

def test_quadrant_masks_cover_bbox():
    fov = np.zeros((8, 8), bool)
    fov[0:8, 0:8] = True
    q = quadrant_masks(fov)
    assert set(q) == {"superior_left", "superior_right", "inferior_left", "inferior_right"}
    total = sum(qm.sum() for qm in q.values())
    assert total == fov.sum()

if __name__ == "__main__":
    for fn in [test_largest_component_drops_specks, test_n_components,
               test_vertical_extent, test_centroid, test_quadrant_masks_cover_bbox]:
        fn()
    print("ALL PASS")
