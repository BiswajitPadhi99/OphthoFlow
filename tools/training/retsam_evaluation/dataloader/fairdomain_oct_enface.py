import numpy as np

from dataloader._base import RetSAMEvalDataset


class FairDomainOCTEnfaceDataset(RetSAMEvalDataset):
    def __init__(self, samples_csv_path, image_size=640, **kwargs):
        super().__init__(samples_csv_path, task_type="od_oc", image_size=image_size)

    def decode_mask(self, mask_path, crop_coords):
        arr = np.load(mask_path)
        out = np.zeros(arr.shape, dtype=np.uint8)
        out[arr == -1] = 1
        out[arr == -2] = 2
        return self._crop_resize_nearest(out, crop_coords)
