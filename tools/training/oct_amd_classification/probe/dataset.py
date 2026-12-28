from __future__ import annotations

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


class OCTAMDDataset(Dataset):

    def __init__(self, csv_path: str, path_column: str, label_column: str,
                 transform=None, subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.path_column = path_column
        self.label_column = label_column
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row[self.path_column]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(float(row[self.label_column]), dtype=torch.float32)
        return img, label


def compute_pos_weight(csv_path: str, label_column: str) -> float:
    df = pd.read_csv(csv_path, usecols=[label_column])
    n_pos = int((df[label_column] == 1).sum())
    n_neg = int((df[label_column] == 0).sum())
    if n_pos == 0:
        raise ValueError(f"No positive samples in {csv_path}")
    return n_neg / n_pos


def check_source_dataset(csv_path: str, source_column: str, expected_names) -> None:
    df = pd.read_csv(csv_path, usecols=[source_column])
    found = set(df[source_column].astype(str).unique())
    expected = set(str(x) for x in expected_names)
    if found != expected:
        raise ValueError(
            f"source_dataset sanity check failed for {csv_path}: "
            f"found {sorted(found)}, expected {sorted(expected)}")
