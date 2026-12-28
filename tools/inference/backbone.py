from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))

import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

RETFOUND_REPO = _os.path.expandvars("${EYEAI_ROOT}/upstream/RETFound")
_WEIGHTS_ROOT = Path(RETFOUND_REPO) / "weights"
BACKBONE_WEIGHTS = {
    "RETFound-CFP": str(_WEIGHTS_ROOT / "RETFound_mae_natureCFP" / "RETFound_mae_natureCFP.pth"),
    "RETFound-OCT": str(_WEIGHTS_ROOT / "RETFound_mae_natureOCT" / "RETFound_mae_natureOCT.pth"),
}

_BACKBONE_CACHE: dict[tuple[str, str], nn.Module] = {}


def _ensure_retfound_on_path(retfound_repo: str = RETFOUND_REPO) -> None:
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
        return x[:, 0], x[:, 1:].mean(dim=1)


def _build(weights_path: str, img_size: int, device) -> nn.Module:
    _ensure_retfound_on_path()
    import models_vit
    from util.pos_embed import interpolate_pos_embed

    class DualPoolViT(_DualPoolViT, models_vit.VisionTransformer):
        pass

    backbone = DualPoolViT(
        img_size=img_size, patch_size=16, embed_dim=1024, depth=24, num_heads=16,
        mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        num_classes=1000, drop_path_rate=0.0, global_pool=False,
    )
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    interpolate_pos_embed(backbone, state)
    backbone.load_state_dict(state, strict=False)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    return backbone.to(device)


def get_backbone(backbone_id: str, img_size: int = 224, device: str | torch.device = "cpu") -> nn.Module:
    if backbone_id not in BACKBONE_WEIGHTS:
        raise ValueError(f"unknown backbone_id: {backbone_id!r}")
    key = (backbone_id, str(device))
    if key not in _BACKBONE_CACHE:
        _BACKBONE_CACHE[key] = _build(BACKBONE_WEIGHTS[backbone_id], img_size, device)
    return _BACKBONE_CACHE[key]


class ProbeHead(nn.Module):

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        y = self.net(x)
        return y.squeeze(-1) if self.out_dim == 1 else y
