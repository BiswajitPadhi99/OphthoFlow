import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from utils import IMAGENET_MEAN, IMAGENET_STD


def build_transforms(cfg, train):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    size = cfg["img_size"]
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(cfg["rrc_scale_min"], 1.0)),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandAugment(num_ops=cfg["randaug_num_ops"], magnitude=cfg["randaug_magnitude"]),
            T.ToTensor(),
            norm,
            T.RandomErasing(p=cfg["random_erasing_p"]),
        ])
    return T.Compose([
        T.Resize(int(size * 256 / 224)),
        T.CenterCrop(size),
        T.ToTensor(),
        norm,
    ])


class ModalityDataset(Dataset):
    def __init__(self, csv_path, cfg, train):
        self.df = pd.read_csv(csv_path)
        self.path_col = cfg["path_column"]
        self.label_col = cfg["label_column"]
        self.tf = build_transforms(cfg, train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row[self.path_col]).convert("RGB")
        x = self.tf(img)
        y = torch.tensor(int(row[self.label_col]), dtype=torch.long)
        return x, y
