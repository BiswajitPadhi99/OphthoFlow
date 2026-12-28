from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision import transforms

ImageInput = "str | Path | Image.Image | np.ndarray"


def build_eval_transform(img_size: int = 224) -> transforms.Compose:
    resize_size = int(img_size / (224 / 256))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def _to_pil(image) -> Image.Image:
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    raise TypeError(f"unsupported image input type: {type(image)!r}")


def load_image(image, img_size: int = 224, transform: transforms.Compose | None = None) -> torch.Tensor:
    if transform is None:
        transform = build_eval_transform(img_size)
    return transform(_to_pil(image))
