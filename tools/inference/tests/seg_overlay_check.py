import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image
from seg.overlay import render_overlay

def test_overlay_writes_png_same_size():
    rgb = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((64, 64), np.uint8); mask[20:40, 20:40] = 2
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "ov.png")
        render_overlay(rgb, mask, "cup_disc_segmentation", out)
        assert os.path.exists(out)
        im = np.array(Image.open(out))
        assert im.shape[:2] == (64, 64)
        assert im[30, 30].sum() > 0

if __name__ == "__main__":
    test_overlay_writes_png_same_size()
    print("ALL PASS")
