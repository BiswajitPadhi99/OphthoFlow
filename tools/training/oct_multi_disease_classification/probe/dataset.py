from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
RESIZE_SIZE = 256


def build_train_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    resize_size = int(img_size / (224 / 256))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomResizedCrop(
            img_size, scale=(0.2, 1.0),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def build_eval_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    resize_size = int(img_size / (224 / 256))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def target_columns(targets: list[str]) -> list[str]:
    return [f"target_{t}" for t in targets]


class MultiDiseaseDataset(Dataset):

    def __init__(self, csv_path: str, targets: list[str], path_column: str,
                 transform=None, subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.path_column = path_column
        self.target_cols = target_columns(targets)
        self.transform = transform
        self.targets = df[self.target_cols].to_numpy(dtype=np.float32)
        self.paths = df[path_column].to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.from_numpy(self.targets[idx])
        return img, target


def compute_pos_weight_per_target(csv_path: str, targets: list[str]) -> np.ndarray:
    cols = target_columns(targets)
    df = pd.read_csv(csv_path, usecols=cols)
    pw = np.zeros(len(cols), dtype=np.float64)
    for i, c in enumerate(cols):
        col = df[c]
        n_pos = int((col == 1).sum())
        n_neg = int((col == 0).sum())
        if n_pos == 0:
            raise ValueError(f"No positive samples for {c} in {csv_path}")
        pw[i] = n_neg / n_pos
    return pw


def positive_rate_per_target(csv_path: str, targets: list[str]) -> np.ndarray:
    cols = target_columns(targets)
    df = pd.read_csv(csv_path, usecols=cols)
    rates = np.zeros(len(cols), dtype=np.float64)
    for i, c in enumerate(cols):
        col = df[c]
        n_pos = int((col == 1).sum())
        n_neg = int((col == 0).sum())
        rates[i] = n_pos / max(1, n_pos + n_neg)
    return rates
