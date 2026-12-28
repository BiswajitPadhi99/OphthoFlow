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


class CFPDataset(Dataset):

    def __init__(self, csv_path: str, label_column: str, transform=None,
                 subset_n: int | None = None, remap_offset: int = 0):
        df = pd.read_csv(csv_path)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.label_column = label_column
        self.transform = transform
        self.remap_offset = int(remap_offset)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(int(row[self.label_column]) + self.remap_offset, dtype=torch.long)
        return img, label

    def labels(self) -> np.ndarray:
        return self.df[self.label_column].to_numpy().astype(int) + self.remap_offset
