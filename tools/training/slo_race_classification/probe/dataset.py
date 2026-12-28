from __future__ import annotations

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


class EthnicityDataset(Dataset):

    LABEL = "_label_zero_indexed"

    def __init__(self, csv_path: str, label_column: str, transform=None,
                 label_remap_offset: int = 0, subset_n: int | None = None, seed: int = 42):
        df = pd.read_csv(csv_path).copy()
        df[self.LABEL] = df[label_column].astype(int) + label_remap_offset
        if subset_n is not None and subset_n < len(df):
            frac = subset_n / len(df)
            df = (df.groupby(self.LABEL, group_keys=False)
                    .apply(lambda g: g.sample(n=max(min(len(g), 5), round(len(g) * frac)),
                                              random_state=seed))
                    .reset_index(drop=True))
        self.df = df
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(int(row[self.LABEL]), dtype=torch.long)
        return img, label

    def class_counts(self, num_classes: int) -> list[int]:
        counts = self.df[self.LABEL].value_counts()
        return [int(counts.get(c, 0)) for c in range(num_classes)]

    def sampler_weights(self) -> torch.Tensor:
        labels = self.df[self.LABEL]
        counts = labels.value_counts()
        weights = labels.map(lambda c: 1.0 / counts[c]).to_numpy()
        return torch.as_tensor(weights, dtype=torch.double)
