from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from torchvision import transforms


IMG_SIZE = 224


def _resize_size(img_size: int) -> int:
    return int(img_size / (224 / 256))


def build_train_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(_resize_size(img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomResizedCrop(
            img_size, scale=(0.8, 1.0),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def build_eval_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(_resize_size(img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


class MultiLabelDataset(Dataset):

    def __init__(self, csv_path: str, labels: list[str], path_column: str,
                 transform=None, subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.path_column = path_column
        self.label_cols = list(labels)
        self.transform = transform
        self.targets = df[self.label_cols].to_numpy(dtype=np.float32)
        self.paths = df[path_column].to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.from_numpy(self.targets[idx])
        return img, target


def compute_pos_weight_per_label(csv_path: str, labels: list[str]) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=labels)
    pw = np.zeros(len(labels), dtype=np.float64)
    for i, c in enumerate(labels):
        col = df[c]
        n_pos = int((col == 1).sum())
        n_neg = int((col == 0).sum())
        if n_pos == 0:
            raise ValueError(f"No positive samples for {c} in {csv_path}")
        pw[i] = n_neg / n_pos
    return pw


def pos_weight_from_class_weights_json(json_path: str, labels: list[str]) -> np.ndarray:
    with open(json_path) as f:
        cw = json.load(f)
    pw_map = cw["pos_weight"]
    return np.array([float(pw_map[l]) for l in labels], dtype=np.float64)


def positive_rate_per_label(csv_path: str, labels: list[str]) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=labels)
    rates = np.zeros(len(labels), dtype=np.float64)
    for i, c in enumerate(labels):
        col = df[c]
        n_pos = int((col == 1).sum())
        n_neg = int((col == 0).sum())
        rates[i] = n_pos / max(1, n_pos + n_neg)
    return rates
