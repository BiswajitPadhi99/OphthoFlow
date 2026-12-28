from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

BINARY_TARGETS = ["diabetic_retinopathy", "macular_edema", "normal"]
N_BINARY = 3
GLAUCOMA_SLICE = slice(3, 6)
N_GLAUCOMA_CLASSES = 3
N_LOGITS = N_BINARY + N_GLAUCOMA_CLASSES


def _ensure_retfound_on_path(retfound_repo: str) -> None:
    p = str(Path(retfound_repo).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


class _DualPoolViT:

    def forward_dual(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls = x[:, 0]
        mean_patch = x[:, 1:].mean(dim=1)
        return cls, mean_patch


def build_backbone(retfound_repo: str, weights_path: str, img_size: int = 224,
                   device: str | torch.device = "cuda") -> nn.Module:
    _ensure_retfound_on_path(retfound_repo)
    import models_vit
    from util.pos_embed import interpolate_pos_embed

    base = models_vit.VisionTransformer

    class DualPoolViT(_DualPoolViT, base):
        pass

    from functools import partial
    backbone = DualPoolViT(
        img_size=img_size,
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        num_classes=1000,
        drop_path_rate=0.0,
        global_pool=False,
    )

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    interpolate_pos_embed(backbone, state)
    msg = backbone.load_state_dict(state, strict=False)
    print(f"[backbone] missing keys: {len(msg.missing_keys)}, unexpected: {len(msg.unexpected_keys)}")
    if msg.unexpected_keys:
        print(f"[backbone] unexpected (first 5): {msg.unexpected_keys[:5]}")
    if msg.missing_keys:
        print(f"[backbone] missing    (first 5): {msg.missing_keys[:5]}")

    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    backbone.to(device)
    return backbone


class MLPHead(nn.Module):

    def __init__(self, in_dim: int, hidden_dim: int = 512, dropout: float = 0.1,
                 n_logits: int = N_LOGITS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_logits),
        )

    def forward(self, x):
        return self.net(x)


def pool_features(cls: torch.Tensor, mean_patch: torch.Tensor, pool: str) -> torch.Tensor:
    if pool == "cls":
        return cls
    if pool == "cls_patch":
        return torch.cat([cls, mean_patch], dim=-1)
    raise ValueError(f"unknown pool: {pool!r}")


def head_in_dim(pool: str, embed_dim: int = 1024) -> int:
    return embed_dim if pool == "cls" else 2 * embed_dim
