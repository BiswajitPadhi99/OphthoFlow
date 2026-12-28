from __future__ import annotations

import torch
import torch.nn as nn


def build_loss(class_weights: torch.Tensor) -> nn.Module:
    return nn.CrossEntropyLoss(weight=class_weights)
