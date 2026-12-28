from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CFPAllRowsDataset, build_eval_transform
from probe.model import build_backbone, head_in_dim, pool_features
from probe.utils import set_seed


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subset_n", type=int, default=None, help="dry-run: only the first N rows")
    ap.add_argument("--cache_root", default=None, help="override cfg cache_root (dry-run)")
    return ap.parse_args()


@torch.no_grad()
def extract(backbone, loader, pool, n_rows, feat_dim, device, amp):
    backbone.eval()
    feats = torch.empty((n_rows, feat_dim), dtype=torch.float32)
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, idxs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
        f = pool_features(cls, mp, pool).float().cpu()
        feats[idxs] = f
    return feats


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])

    pool = cfg["pool"]
    feat_dim = head_in_dim(pool)
    cache_root = Path(args.cache_root or cfg["cache_root"])
    cache_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print(f"device={device} gpu={torch.cuda.get_device_name(0)} pool={pool} feat_dim={feat_dim}", flush=True)

    transform = build_eval_transform(cfg["img_size"])
    ds = CFPAllRowsDataset(cfg["val_csv"], cfg["path_column"], transform=transform,
                           subset_n=args.subset_n)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)
    print(f"val rows to extract: {len(ds)} (source={cfg['val_csv']})", flush=True)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)

    t0 = time.time()
    feats = extract(backbone, loader, pool, len(ds), feat_dim, device, cfg["amp"])
    print(f"extracted features {tuple(feats.shape)} in {time.time()-t0:.1f}s", flush=True)
    print(f"feature mean={feats.mean().item():.4f} std={feats.std().item():.4f}", flush=True)

    torch.save(feats, cache_root / "val_features.pt")
    ds.df.to_csv(cache_root / "val_labels.csv", index=False)

    metadata = {
        "weights_path": cfg["weights_path"],
        "retfound_repo": cfg["retfound_repo"],
        "img_size": cfg["img_size"],
        "pool": pool,
        "feature_dim": feat_dim,
        "dtype": "float32",
        "transform": "Resize(256,BICUBIC)->CenterCrop(224)->ToTensor->Normalize(ImageNet)",
        "source_val_csv": cfg["val_csv"],
        "path_column": cfg["path_column"],
        "row_count": len(ds),
        "subset_n": args.subset_n,
        "extraction_timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    with open(cache_root / "val_features_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"wrote cache to {cache_root}", flush=True)


if __name__ == "__main__":
    main()
