from dataloader._base import RetSAMEvalDataset


class DriveDataset(RetSAMEvalDataset):
    def __init__(self, samples_csv_path, image_size=640, **kwargs):
        super().__init__(samples_csv_path, task_type="vessel_binary", image_size=image_size)

    def decode_mask(self, mask_path, crop_coords):
        return self._decode_binary_mask(mask_path, crop_coords)
