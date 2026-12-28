import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from seg.fov import detect_fov

def _disc_image(size=200, r=80):
    yy, xx = np.ogrid[:size, :size]
    c = size // 2
    disc = (yy - c) ** 2 + (xx - c) ** 2 <= r * r
    img = np.zeros((size, size, 3), np.uint8)
    img[disc] = (180, 120, 90)
    return img, disc

def test_detect_fov_recovers_circle():
    img, disc = _disc_image()
    fov = detect_fov(img)
    iou = (fov & disc).sum() / (fov | disc).sum()
    assert iou > 0.95, iou
    assert fov.dtype == bool

def test_detect_fov_full_frame_when_no_border():
    img = np.full((100, 100, 3), 150, np.uint8)
    fov = detect_fov(img)
    assert fov.mean() > 0.99

if __name__ == "__main__":
    test_detect_fov_recovers_circle()
    test_detect_fov_full_frame_when_no_border()
    print("ALL PASS")
