import torch
import torch.nn.functional as F


def binary_focal_loss(logits, targets, alpha, gamma):
    targets = targets.type_as(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t) ** gamma * ce
    return loss.mean()
