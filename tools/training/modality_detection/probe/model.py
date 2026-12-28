import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def build_model(cfg):
    weights = ResNet50_Weights[cfg["imagenet_weights"]]
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, cfg["num_classes"])
    for p in model.parameters():
        p.requires_grad = True
    return model
