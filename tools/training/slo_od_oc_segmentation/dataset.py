import paths

import torch
from dataloader.fairdomain_slo import FairDomainSLODataset


class SLOSegDataset(FairDomainSLODataset):
    def __init__(self, samples_csv, split=None, augment=False, image_size=640):
        super().__init__(samples_csv, image_size=image_size)
        if split is not None:
            self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def _augment(self, image, mask):
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2]); mask = torch.flip(mask, dims=[1])
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[1]); mask = torch.flip(mask, dims=[0])
        k = int(torch.randint(0, 4, (1,)).item())
        if k:
            image = torch.rot90(image, k, dims=[1, 2]); mask = torch.rot90(mask, k, dims=[0, 1])
        return image.contiguous(), mask.contiguous()

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        image = item["image_tensor"]
        mask = item["mask"]
        if self.augment:
            image, mask = self._augment(image, mask)
        return image, mask
