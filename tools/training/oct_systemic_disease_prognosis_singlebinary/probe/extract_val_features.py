from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import AllRowsDataset, build_eval_transform
from probe.model import build_backbone, head_in_dim, pool_features
from probe.utils import set_seed


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subset_n", type=int, default=None,
                    help="dry-run: only extract the first N val rows")
    return ap.parse_args()


@torch.no_grad()
def extract(backbone, loader, pool, device, amp):
    backbone.eval()
    feats = []
    autocast_ctx = (torch.cuda.amp.autocast(dtype=torch.float16) if amp
                    else torch.cuda.amp.autocast(enabled=False))
    for imgs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
        feats.append(pool_features(cls, mp, pool).float().cpu())
    return torch.cat(feats)


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])

    pool = cfg["pool"]
    cache_root = Path(cfg["cache_root"])
    cache_root.mkdir(parents=True, exist_ok=True)
    Path(cfg["log_root"]).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    print(f"device={device} gpu={torch.cuda.get_device_name(0)} modality=OCT pool={pool}", flush=True)

    ds = AllRowsDataset(cfg["val_csv"], cfg.get("path_column", "filepath"),
                        transform=build_eval_transform(cfg["img_size"]),
                        subset_n=args.subset_n)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)
    print(f"val rows to extract: {len(ds)}", flush=True)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)

    t0 = time.time()
    feats = extract(backbone, loader, pool, device, cfg["amp"])
    dt = time.time() - t0
    exp_dim = head_in_dim(pool)
    assert feats.shape == (len(ds), exp_dim), f"feature shape {tuple(feats.shape)} != ({len(ds)}, {exp_dim})"
    print(f"features={tuple(feats.shape)} dtype={feats.dtype} "
          f"mean={feats.mean():.4f} std={feats.std():.4f} extracted in {dt:.1f}s", flush=True)

    feats_path = cache_root / "val_features.pt"
    labels_path = cache_root / "val_labels.csv"
    meta_path = cache_root / "val_features_metadata.json"

    torch.save(feats, feats_path)
    ds.df.to_csv(labels_path, index=False)
    meta = {
        "modality": "OCT",
        "pool": pool,
        "feature_dim": exp_dim,
        "n_rows": int(len(ds)),
        "val_csv": str(cfg["val_csv"]),
        "weights_path": str(cfg["weights_path"]),
        "retfound_repo": str(cfg["retfound_repo"]),
        "img_size": int(cfg["img_size"]),
        "amp_fp16_extraction": bool(cfg["amp"]),
        "stored_dtype": "float32",
        "normalization": "IMAGENET_DEFAULT_MEAN/STD (timm)",
        "transform": "convert(RGB) -> Resize(256,bicubic) -> CenterCrop(224) -> ToTensor -> Normalize",
        "subset_n": args.subset_n,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "extract_seconds": round(dt, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {feats_path}\nwrote {labels_path}\nwrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()
