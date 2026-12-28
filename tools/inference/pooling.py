from __future__ import annotations

import torch


def pool_features(cls: torch.Tensor, mean_patch: torch.Tensor, pool: str) -> torch.Tensor:
    if pool == "cls":
        return cls
    if pool == "cls_patch":
        return torch.cat([cls, mean_patch], dim=-1)
    raise ValueError(f"unknown pool: {pool!r}")


def head_in_dim(pool: str, embed_dim: int = 1024) -> int:
    return embed_dim if pool == "cls" else 2 * embed_dim
