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

    def __init__(self, csv_path: str, label_column: str, path_column: str,
                 field_column: str, field_filter: str,
                 transform=None, subset_n: int | None = None):
        df = pd.read_csv(csv_path)
        n0 = len(df)
        df = df[df[field_column] == field_filter].reset_index(drop=True)
        print(f"[dataset] {csv_path}: filtered {n0} -> {len(df)} rows "
              f"on {field_column} == {field_filter!r}", flush=True)
        if subset_n is not None and subset_n < len(df):
            df = df.iloc[:subset_n].reset_index(drop=True)
        self.df = df
        self.label_column = label_column
        self.path_column = path_column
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
