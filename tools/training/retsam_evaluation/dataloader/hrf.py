from dataloader._base import RetSAMEvalDataset


class HrfDataset(RetSAMEvalDataset):
    def __init__(self, samples_csv_path, image_size=640, **kwargs):
        super().__init__(samples_csv_path, task_type="vessel_binary", image_size=image_size)

    def decode_mask(self, mask_path, crop_coords):
        arr = self._read_mask_array(mask_path)
        arr = (arr > 127).astype("uint8") * 255
        r = self._crop_resize_nearest(arr, crop_coords)
        return (r > 0).astype("uint8")
