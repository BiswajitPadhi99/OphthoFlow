from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224

BINARY_COLUMNS = ["diabetic_retinopathy", "macular_edema", "normal"]
GLAUCOMA_COLUMN = "glaucoma"
TARGET_COLUMNS = BINARY_COLUMNS + [GLAUCOMA_COLUMN]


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


class RetinaSLODataset(Dataset):

    def __init__(self, csv_path: str, path_column: str, transform=None,
                 subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.path_column = path_column
        self.transform = transform
        self.targets = df[TARGET_COLUMNS].to_numpy(dtype=np.float32)
        self.paths = df[path_column].to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.from_numpy(self.targets[idx])
        return img, target


def positive_rate_binary(csv_path: str) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=BINARY_COLUMNS)
    rates = np.zeros(len(BINARY_COLUMNS), dtype=np.float64)
    for i, c in enumerate(BINARY_COLUMNS):
        col = df[c]
        n_pos = int((col == 1).sum())
        n_neg = int((col == 0).sum())
        rates[i] = n_pos / max(1, n_pos + n_neg)
    return rates


def compute_pos_weight_binary(csv_path: str) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=BINARY_COLUMNS)
    pw = np.zeros(len(BINARY_COLUMNS), dtype=np.float64)
    for i, c in enumerate(BINARY_COLUMNS):
        col = df[c]
        n_pos = int((col == 1).sum())
        n_neg = int((col == 0).sum())
        if n_pos == 0:
            raise ValueError(f"No positive samples for {c} in {csv_path}")
        pw[i] = n_neg / n_pos
    return pw


def compute_glaucoma_class_weights(csv_path: str, n_classes: int = 3) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=[GLAUCOMA_COLUMN])
    col = df[GLAUCOMA_COLUMN].dropna().astype(int)
    n_labeled = int(len(col))
    counts = col.value_counts()
    w = np.empty(n_classes, dtype=np.float64)
    for c in range(n_classes):
        n_c = int(counts.get(c, 0))
        if n_c == 0:
            raise ValueError(f"glaucoma class {c} has no labeled examples in {csv_path}")
        w[c] = n_labeled / (n_classes * n_c)
    return w


def glaucoma_class_counts(csv_path: str, n_classes: int = 3) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=[GLAUCOMA_COLUMN])
    col = df[GLAUCOMA_COLUMN].dropna().astype(int)
    counts = col.value_counts()
    return np.array([int(counts.get(c, 0)) for c in range(n_classes)], dtype=np.int64)
