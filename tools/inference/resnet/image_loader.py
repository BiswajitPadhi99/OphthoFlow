from __future__ import annotations

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_rgb_imagenet(image, img_size: int = 224, resize_mode: str = "crop") -> torch.Tensor:
    if isinstance(image, Image.Image):
        img = image
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image.astype(np.uint8))
    else:
        img = Image.open(str(image))
    img = img.convert("RGB")
    if resize_mode == "stretch":
        geom = [T.Resize((img_size, img_size))]
    elif resize_mode == "crop":
        geom = [T.Resize(int(img_size * 256 / 224)), T.CenterCrop(img_size)]
    else:
        raise ValueError(f"unknown resize_mode {resize_mode!r} (expected 'crop' or 'stretch')")
    tf = T.Compose(geom + [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return tf(img).unsqueeze(0)
