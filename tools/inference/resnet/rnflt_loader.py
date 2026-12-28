from __future__ import annotations

import numpy as np
import torch


def load_rnflt(image, img_size: int = 200) -> torch.Tensor:
    if isinstance(image, np.ndarray):
        arr = image.astype(np.float32)
    else:
        arr = np.load(str(image)).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"RNFLT map must be 2-D, got shape {arr.shape}")
    if arr.shape[0] != img_size or arr.shape[1] != img_size:
        from skimage.transform import resize as sk_resize
        arr = sk_resize(arr, (img_size, img_size),
                        preserve_range=True, anti_aliasing=True).astype(np.float32)
    x = np.ascontiguousarray(arr[np.newaxis, np.newaxis, :, :])
    return torch.from_numpy(x)
