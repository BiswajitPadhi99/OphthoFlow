import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from seg.derive import derive_cup_disc

def _nested_disc_cup(size=100, disc_r=30, cup_r=15, cup_dy=0):
    yy, xx = np.ogrid[:size, :size]
    c = size // 2
    disc = (yy - c) ** 2 + (xx - c) ** 2 <= disc_r ** 2
    cup = (yy - (c + cup_dy)) ** 2 + (xx - c) ** 2 <= cup_r ** 2
    m = np.zeros((size, size), np.uint8)
    m[disc] = 1
    m[cup] = 2
    return m

def test_cdr_values():
    m = _nested_disc_cup(disc_r=30, cup_r=15)
    out = derive_cup_disc(m)
    assert abs(out["metrics"]["vertical_cdr"] - 0.5) < 0.05, out["metrics"]
    assert abs(out["metrics"]["area_cdr"] - 0.25) < 0.05, out["metrics"]
    assert out["sanity"]["disc_found"] and out["sanity"]["cup_found"]
    assert out["sanity"]["single_disc_component"]
    assert out["sanity"]["cup_within_disc"]
    assert out["provenance"]["disc_area_px"] > out["provenance"]["cup_area_px"] > 0

def test_cup_offset_direction_inferior():
    m = _nested_disc_cup(cup_dy=8)
    out = derive_cup_disc(m)
    assert out["metrics"]["cup_offset_direction"] == "inferior", out["metrics"]

def test_empty_disc_sane():
    m = np.zeros((50, 50), np.uint8)
    out = derive_cup_disc(m)
    assert out["sanity"]["disc_found"] is False
    assert out["metrics"]["vertical_cdr"] is None

if __name__ == "__main__":
    test_cdr_values(); test_cup_offset_direction_inferior(); test_empty_disc_sane()
    print("ALL PASS")
