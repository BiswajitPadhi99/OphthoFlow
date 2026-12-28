from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def build_resnet50(in_channels: int = 1, num_classes: int = 1,
                   imagenet_weights: str | None = None) -> nn.Module:
    weights = ResNet50_Weights[imagenet_weights] if imagenet_weights else None
    model = resnet50(weights=weights)
    if in_channels != 3:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2,
                                padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_resnet(checkpoint: str, in_channels: int, num_classes: int, device) -> nn.Module:
    model = build_resnet50(in_channels, num_classes, imagenet_weights=None).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model
