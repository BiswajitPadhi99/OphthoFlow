import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

RETSAM_REPO = _os.path.expandvars("${EYEAI_ROOT}/upstream/RetSAM")
if RETSAM_REPO not in sys.path:
    sys.path.insert(0, RETSAM_REPO)

from inference_modules.image_processor import ImageProcessor
from inference_modules.config import InferenceConfig

TASK_TYPES = ("od_oc", "vessel_binary", "dr_lesion")


class RetSAMEvalDataset(Dataset):

    def __init__(self, samples_csv_path, task_type, image_size=640):
        assert task_type in TASK_TYPES, f"unknown task_type {task_type!r}"
        self.df = pd.read_csv(samples_csv_path)
        self.task_type = task_type
        self.image_size = image_size
        self.image_processor = ImageProcessor()
        self.config = InferenceConfig()

    def __len__(self):
        return len(self.df)

    def decode_mask(self, mask_path, crop_coords):
        raise NotImplementedError

    def _read_mask_array(self, mask_path):
        arr = np.array(Image.open(mask_path))
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr

    def _crop_resize_nearest(self, arr, crop_coords):
        h, w = arr.shape[:2]
        ymin = min(int(crop_coords["ymin"]), h)
        ymax = min(int(crop_coords["ymax"]), h)
        xmin = min(int(crop_coords["xmin"]), w)
        xmax = min(int(crop_coords["xmax"]), w)
        cropped = arr[ymin:ymax, xmin:xmax]
        if cropped.size == 0:
            cropped = arr
        return cv2.resize(cropped.astype(np.uint8), (self.image_size, self.image_size),
                          interpolation=cv2.INTER_NEAREST)

    def _decode_binary_mask(self, mask_path, crop_coords):
        r = self._crop_resize_nearest(self._read_mask_array(mask_path), crop_coords)
        return (r > 0).astype(np.uint8)

    def _decode_3class_odoc_paper(self, mask_path, crop_coords):
        r = self._crop_resize_nearest(self._read_mask_array(mask_path), crop_coords)
        out = np.zeros_like(r, dtype=np.uint8)
        out[r > 0] = 1
        out[r > 250] = 2
        return out

    def _decode_3class_odoc_direct(self, mask_path, crop_coords):
        r = self._crop_resize_nearest(self._read_mask_array(mask_path), crop_coords)
        out = np.zeros_like(r, dtype=np.uint8)
        out[r == 1] = 1
        out[r == 2] = 2
        return out

    def _row_metadata(self, row):
        skip = {"image_id", "image_path", "mask_path"}
        return {k: row[k] for k in row.index if k not in skip}

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self.image_processor.load_and_preprocess(str(row["image_path"]))
        image_tensor = img["tensor"].squeeze(0)
        crop = img["crop_coords"]
        ow, oh = img["original_shape"]
        resized_rgb = np.ascontiguousarray(img["resized"])

        mask_np = self.decode_mask(str(row["mask_path"]), crop)
        mask = torch.from_numpy(np.ascontiguousarray(mask_np).astype(np.int64))

        return {
            "image_id": str(row["image_id"]),
            "image_tensor": image_tensor,
            "image_original": resized_rgb,
            "mask": mask,
            "crop_coords": (int(crop["ymin"]), int(crop["ymax"]), int(crop["xmin"]), int(crop["xmax"])),
            "original_shape": (int(oh), int(ow)),
            "metadata": self._row_metadata(row),
        }
