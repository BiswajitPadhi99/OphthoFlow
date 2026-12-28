from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from torchvision import transforms


IMG_SIZE = 224


def build_train_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    resize_size = int(img_size / (224 / 256))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomResizedCrop(
            img_size, scale=(0.8, 1.0),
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


class SingleDiseaseDataset(Dataset):

    def __init__(self, csv_path: str, disease: str, path_column: str,
                 transform=None, subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        df = df[df[disease].notna()].reset_index(drop=True)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.disease = disease
        self.path_column = path_column
        self.transform = transform
        self.labels = df[disease].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row[self.path_column]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(float(self.labels[idx]), dtype=torch.float32)
        return img, label


class AllRowsDataset(Dataset):

    def __init__(self, csv_path: str, path_column: str, transform=None,
                 subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.path_column = path_column
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row[self.path_column]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


def balanced_sample_weights(labels: np.ndarray) -> torch.Tensor:
    labels = np.asarray(labels).astype(np.int64)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"need both classes for balanced sampling (pos={n_pos}, neg={n_neg})")
    w = np.where(labels == 1, 1.0 / n_pos, 1.0 / n_neg).astype(np.float64)
    return torch.from_numpy(w)
