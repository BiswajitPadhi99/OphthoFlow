from __future__ import annotations

import json

import numpy as np


def load_class_weights(class_weights_json: str, num_classes: int) -> np.ndarray:
    with open(class_weights_json) as f:
        blob = json.load(f)
    label_to_idx = blob["label_to_idx"]
    weights_by_name = blob["class_weights"]
    w = np.empty(num_classes, dtype=np.float64)
    filled = np.zeros(num_classes, dtype=bool)
    for name, idx in label_to_idx.items():
        if idx < 0 or idx >= num_classes:
            raise ValueError(f"label_idx {idx} for {name!r} out of range [0,{num_classes})")
        if name not in weights_by_name:
            raise ValueError(f"class {name!r} missing from class_weights")
        w[idx] = float(weights_by_name[name])
        filled[idx] = True
    if not filled.all():
        missing = np.where(~filled)[0].tolist()
        raise ValueError(f"no weight assigned for label_idx {missing}")
    return w
