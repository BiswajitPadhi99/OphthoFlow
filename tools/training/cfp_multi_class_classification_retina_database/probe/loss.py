from __future__ import annotations

import torch
import torch.nn.functional as F

from probe.model import GLAUCOMA_SLICE, N_BINARY


def masked_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor,
                           pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    mask = ~torch.isnan(targets)
    safe_targets = torch.nan_to_num(targets, nan=0.0)
    loss_elementwise = F.binary_cross_entropy_with_logits(
        logits, safe_targets, pos_weight=pos_weight, reduction="none",
    )
    return (loss_elementwise * mask).sum() / mask.sum().clamp(min=1)


def masked_glaucoma_ce(glaucoma_logits: torch.Tensor, glaucoma_target: torch.Tensor,
                       class_weight: torch.Tensor | None = None) -> torch.Tensor:
    mask = ~torch.isnan(glaucoma_target)
    if mask.sum() == 0:
        return (glaucoma_logits.sum() * 0.0)
    sel_logits = glaucoma_logits[mask]
    sel_target = glaucoma_target[mask].long()
    return F.cross_entropy(sel_logits, sel_target, weight=class_weight)


def mixed_loss(logits: torch.Tensor, targets: torch.Tensor,
               bin_pos_weight: torch.Tensor | None = None,
               glaucoma_class_weight: torch.Tensor | None = None) -> torch.Tensor:
    bin_logits = logits[:, :N_BINARY]
    glaucoma_logits = logits[:, GLAUCOMA_SLICE]
    bin_targets = targets[:, :N_BINARY]
    glaucoma_target = targets[:, N_BINARY]

    bce = masked_bce_with_logits(bin_logits, bin_targets, pos_weight=bin_pos_weight)
    ce = masked_glaucoma_ce(glaucoma_logits, glaucoma_target, class_weight=glaucoma_class_weight)
    return bce + ce
