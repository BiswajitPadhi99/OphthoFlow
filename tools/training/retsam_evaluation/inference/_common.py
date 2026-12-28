import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))
import os
import sys

import cv2
import numpy as np
import torch

RETSAM_REPO = _os.path.expandvars("${EYEAI_ROOT}/upstream/RetSAM")
if RETSAM_REPO not in sys.path:
    sys.path.insert(0, RETSAM_REPO)

from inference_modules.model_loader import ModelLoader
from inference_modules.predictor import Predictor
from inference_modules.config import InferenceConfig

HEAD_AV, HEAD_ODOC, HEAD_TESS, HEAD_MYOPIA, HEAD_LESION = 0, 1, 2, 3, 4


def load_model(checkpoint, output_channels, device="cuda"):
    loader = ModelLoader(device=device)
    model = loader.load(checkpoint, multitask=True, output_channels=tuple(output_channels))
    return model


def make_predictor(device="cuda", enable_noise_filter=True):
    return Predictor(device=device, enable_noise_filter=enable_noise_filter)


def task_names():
    return list(InferenceConfig().task_names)


def extract_prediction(predictions, task_type, prediction_class=None):
    if task_type == "od_oc":
        logits = predictions[HEAD_ODOC][0]
        cls = torch.argmax(logits, dim=0)
        return cls.to(torch.uint8).cpu().numpy()
    if task_type == "vessel_binary":
        logits = predictions[HEAD_AV][0]
        probs = torch.sigmoid(logits)
        vessel = (probs[0] > 0.5) | (probs[1] > 0.5)
        return vessel.to(torch.uint8).cpu().numpy()
    if task_type == "dr_lesion":
        if prediction_class is None:
            raise ValueError("dr_lesion requires prediction_class (e.g. 2 = exudate)")
        logits = predictions[HEAD_LESION][0]
        cls = torch.argmax(logits, dim=0)
        return (cls == int(prediction_class)).to(torch.uint8).cpu().numpy()
    raise ValueError(f"unknown task_type {task_type!r}")


def save_prediction(pred_np, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, pred_np.astype(np.uint8))


def load_prediction(path):
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"failed to read prediction {path}")
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.uint8)
