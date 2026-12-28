import gzip

import numpy as np

from dataloader._base import RetSAMEvalDataset


class HeiMedDataset(RetSAMEvalDataset):
    def __init__(self, samples_csv_path, image_size=640, **kwargs):
        super().__init__(samples_csv_path, task_type="dr_lesion", image_size=image_size)

    def decode_mask(self, mask_path, crop_coords):
        data = gzip.open(mask_path, "rb").read()
        header = np.frombuffer(data[:12], dtype="<i4")
        flag, width, height = int(header[0]), int(header[1]), int(header[2])
        if flag not in (-43, -42):
            raise ValueError(
                f"Unexpected flag {flag} in {mask_path}; expected -43 or -42"
            )

        body_bytes = width * height * 4
        arr = np.frombuffer(
            data[12 : 12 + body_bytes], dtype="<i4"
        ).reshape((height, width))

        gnd_path = mask_path[:-7] + ".GND"
        lines = open(gnd_path).read().splitlines()
        ex_ids = [
            k for k, line in enumerate(lines, start=1) if "exudate" in line.lower()
        ]

        ex = np.isin(arr, ex_ids).astype(np.uint8)

        return self._crop_resize_nearest(ex, crop_coords)
