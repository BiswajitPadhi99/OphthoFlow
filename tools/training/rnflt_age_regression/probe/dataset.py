from __future__ import annotations

import random

import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RNFLTDataset(Dataset):

    def __init__(self, csv_path: str, path_column: str, label_column: str,
                 img_size: int = 224, augment: bool = False, hflip_prob: float = 0.5,
                 affine: bool = False, degrees: float = 0.0, translate: float = 0.0,
                 scale=None, noise_std: float = 0.0, intensity_scale: float = 0.0,
                 sentinel_fill: float = -2.0, label_long: bool = False,
                 subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.path_column = path_column
        self.label_column = label_column
        self.img_size = img_size
        self.augment = augment
        self.hflip_prob = hflip_prob
        self.label_long = label_long
        self.pre = T.Resize((img_size, img_size))
        self.post = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.affine = bool(affine) and augment
        if self.affine:
            self._affine = v2.RandomAffine(
                degrees=degrees,
                translate=(translate, translate) if translate else None,
                scale=tuple(scale) if scale else None,
                interpolation=v2.InterpolationMode.BILINEAR,
                fill=0.0)

    @staticmethod
    def _png_path(p: str) -> str:
        p = str(p)
        return p[:-4] + ".png" if p.endswith(".npy") else p

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(self._png_path(row[self.path_column])).convert("RGB")
        img = self.pre(img)
        if self.augment and self.hflip_prob > 0 and random.random() < self.hflip_prob:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        x = self.post(img)
        if self.affine:
            x = self._affine(x)
        if self.label_long:
            label = torch.tensor(int(row[self.label_column]), dtype=torch.long)
        else:
            label = torch.tensor(float(row[self.label_column]), dtype=torch.float32)
        return x, label


def check_source_dataset(csv_path: str, source_column: str, expected_names) -> None:
    df = pd.read_csv(csv_path, usecols=[source_column])
    found = set(df[source_column].astype(str).unique())
    expected = set(str(x) for x in expected_names)
    if found != expected:
        raise ValueError(
            f"source_dataset sanity check failed for {csv_path}: "
            f"found {sorted(found)}, expected {sorted(expected)}")
