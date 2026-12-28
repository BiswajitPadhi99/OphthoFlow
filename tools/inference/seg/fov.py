from __future__ import annotations

import numpy as np
from scipy import ndimage


def detect_fov(rgb: np.ndarray, thresh: int = 12) -> np.ndarray:
    if rgb.ndim == 3:
        lum = rgb.mean(axis=2)
    else:
        lum = rgb.astype(np.float32)
    fg = lum > thresh
    fg = ndimage.binary_fill_holes(fg)
    if not fg.any():
        return np.ones(rgb.shape[:2], dtype=bool)
    lbl, n = ndimage.label(fg)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
        fg = lbl == (int(np.argmax(sizes)) + 1)
    return fg.astype(bool)
