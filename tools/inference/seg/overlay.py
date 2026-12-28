from __future__ import annotations

import numpy as np
from PIL import Image

_COLORS = {
    "disc_cup": {1: (0, 200, 0), 2: (255, 60, 60)},
    "vessel": {1: (255, 80, 80)},
    "lesion": {1: (220, 0, 0), 2: (255, 200, 0), 3: (0, 180, 255), 4: (180, 120, 255)},
}


def _palette_for(output_type: str) -> dict:
    if output_type in ("cup_disc_segmentation", "od_oc_segmentation"):
        return _COLORS["disc_cup"]
    if output_type == "vessel_segmentation":
        return _COLORS["vessel"]
    if output_type == "lesion_segmentation":
        return _COLORS["lesion"]
    raise ValueError(f"unknown output_type {output_type!r}")


def render_overlay(rgb: np.ndarray, mask: np.ndarray, output_type: str,
                   out_png: str, alpha: float = 0.5) -> str:
    base = rgb.astype(np.float32).copy()
    if base.ndim == 2:
        base = np.repeat(base[..., None], 3, axis=2)
    for cls, color in _palette_for(output_type).items():
        sel = mask == cls
        if sel.any():
            base[sel] = (1 - alpha) * base[sel] + alpha * np.array(color, np.float32)
    Image.fromarray(base.clip(0, 255).astype(np.uint8)).save(out_png)
    return out_png
