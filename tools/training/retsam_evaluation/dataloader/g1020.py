from dataloader._base import RetSAMEvalDataset


class G1020Dataset(RetSAMEvalDataset):
    def __init__(self, samples_csv_path, image_size=640, **kwargs):
        super().__init__(samples_csv_path, task_type="od_oc", image_size=image_size)

    def decode_mask(self, mask_path, crop_coords):
        return self._decode_3class_odoc_direct(mask_path, crop_coords)
