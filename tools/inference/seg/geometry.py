from __future__ import annotations

import numpy as np
from scipy import ndimage


def largest_component(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    lbl, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return lbl == keep


def n_components(mask: np.ndarray) -> int:
    _, n = ndimage.label(mask.astype(bool))
    return int(n)


def vertical_extent(mask: np.ndarray) -> int:
    rows = np.where(mask.any(axis=1))[0]
    return int(rows.max() - rows.min() + 1) if rows.size else 0


def centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return float("nan"), float("nan")
    return float(ys.mean()), float(xs.mean())


def quadrant_masks(fov: np.ndarray) -> dict[str, np.ndarray]:
    fov = fov.astype(bool)
    ys, xs = np.nonzero(fov)
    if ys.size == 0:
        h, w = fov.shape
        ymid, xmid = h // 2, w // 2
    else:
        ymid = (ys.min() + ys.max() + 1) // 2
        xmid = (xs.min() + xs.max() + 1) // 2
    H, W = fov.shape
    rows = np.arange(H)[:, None]
    cols = np.arange(W)[None, :]
    top = rows < ymid
    left = cols < xmid
    return {
        "superior_left": fov & top & left,
        "superior_right": fov & top & ~left,
        "inferior_left": fov & ~top & left,
        "inferior_right": fov & ~top & ~left,
    }
