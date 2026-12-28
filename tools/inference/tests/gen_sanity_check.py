import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from gen.gen_sanity import degenerate_sanity

def test_good_image():
    g = np.random.RandomState(0).rand(3, 64, 64).astype(np.float32) * 2 - 1
    s = degenerate_sanity(g)
    assert s == {"ok": True, "finite": True, "not_blank": True, "non_constant": True}

def test_all_zero_blank():
    s = degenerate_sanity(np.zeros((3, 64, 64), np.float32))
    assert s["ok"] is False and s["not_blank"] is False and s["non_constant"] is False

def test_constant_nonzero():
    s = degenerate_sanity(np.full((3, 64, 64), 0.5, np.float32))
    assert s["ok"] is False and s["non_constant"] is False

def test_nan():
    g = np.zeros((3, 8, 8), np.float32); g[0, 0, 0] = np.nan
    s = degenerate_sanity(g)
    assert s["finite"] is False and s["ok"] is False

if __name__ == "__main__":
    test_good_image(); test_all_zero_blank(); test_constant_nonzero(); test_nan()
    print("ALL PASS")
