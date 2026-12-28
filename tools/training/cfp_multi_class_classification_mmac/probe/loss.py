from __future__ import annotations

import numpy as np
import torch


def build_weighted_ce(class_weights: np.ndarray, device: torch.device) -> torch.nn.Module:
    w = torch.tensor(class_weights, dtype=torch.float32, device=device)
    return torch.nn.CrossEntropyLoss(weight=w)
