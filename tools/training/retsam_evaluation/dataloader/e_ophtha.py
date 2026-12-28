from dataloader._base import RetSAMEvalDataset


class EOphthaDataset(RetSAMEvalDataset):
    def __init__(self, samples_csv_path, image_size=640, subset=None, **kwargs):
        self.subset = subset
        super().__init__(samples_csv_path, task_type="dr_lesion", image_size=image_size)

    def decode_mask(self, mask_path, crop_coords):
        return self._decode_binary_mask(mask_path, crop_coords)
