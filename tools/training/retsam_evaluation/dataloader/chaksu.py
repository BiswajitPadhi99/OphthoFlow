import numpy as np

from dataloader._base import RetSAMEvalDataset

_STAPLE_LEVELS = np.array([0, 127, 255], dtype=np.int32)


class ChaksuDataset(RetSAMEvalDataset):
    def __init__(self, samples_csv_path, image_size=640, **kwargs):
        super().__init__(samples_csv_path, task_type="od_oc", image_size=image_size)

    @staticmethod
    def _calibrate_staple(arr):
        levels = _STAPLE_LEVELS
        cal = levels[np.argmin(np.abs(arr.astype(np.int32)[..., None] - levels), axis=-1)]
        return cal.astype(np.uint8)

    def decode_mask(self, mask_path, crop_coords):
        arr = self._read_mask_array(mask_path)
        cal = self._calibrate_staple(arr)
        out = np.zeros_like(cal, dtype=np.uint8)
        out[cal > 0] = 1
        out[cal == 255] = 2
        return self._crop_resize_nearest(out, crop_coords)
