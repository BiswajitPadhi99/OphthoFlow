from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor,
                           pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    mask = ~torch.isnan(targets)
    safe_targets = torch.nan_to_num(targets, nan=0.0)
    loss_elementwise = F.binary_cross_entropy_with_logits(
        logits, safe_targets, pos_weight=pos_weight, reduction="none",
    )
    return (loss_elementwise * mask).sum() / mask.sum().clamp(min=1)
