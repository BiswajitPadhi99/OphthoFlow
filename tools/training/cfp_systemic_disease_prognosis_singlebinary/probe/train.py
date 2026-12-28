from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import (CFPSingleDiseaseDataset, balanced_sampler_weights,
                           build_eval_transform, build_train_transform)
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import EpochCSVLogger, compute_metrics, make_run_name, set_seed, snapshot_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


def load_val_cache(cache_root: Path, cfg: dict, disease: str):
    meta_path = cache_root / "val_features_metadata.json"
    if not meta_path.exists():
        raise SystemExit(f"val cache metadata missing at {meta_path} — run extract_val_features.py first")
    meta = json.load(open(meta_path))
    mismatches = []
    if meta["weights_path"] != cfg["weights_path"]:
        mismatches.append(f"weights_path: cache={meta['weights_path']} vs cfg={cfg['weights_path']}")
    if meta["source_val_csv"] != cfg["val_csv"]:
        mismatches.append(f"source_val_csv: cache={meta['source_val_csv']} vs cfg={cfg['val_csv']}")
    if meta["pool"] != cfg["pool"]:
        mismatches.append(f"pool: cache={meta['pool']} vs cfg={cfg['pool']}")
    if meta["img_size"] != cfg["img_size"]:
        mismatches.append(f"img_size: cache={meta['img_size']} vs cfg={cfg['img_size']}")
    if mismatches:
        raise SystemExit("STALE val cache — config mismatch:\n  " + "\n  ".join(mismatches))

    feats_all = torch.load(cache_root / "val_features.pt")
    val_df = pd.read_csv(cache_root / "val_labels.csv")
    if len(val_df) != feats_all.shape[0]:
        raise SystemExit(f"cache row mismatch: features={feats_all.shape[0]} labels={len(val_df)}")
    mask = val_df[disease].notna().to_numpy()
    feats = feats_all[mask]
    labels = val_df.loc[mask, disease].to_numpy().astype(np.float32)
    return feats, labels


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    disease = cfg["disease"]

    run_name = make_run_name(disease)
    out_root = Path(cfg["output_root"])
    log_root = Path(cfg["log_root"])
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    cfg["_run_name"] = run_name
    snapshot_config(cfg, run_dir)

    csv_logger = EpochCSVLogger(run_dir / "train_log.csv")
    stdout_log = open(log_root / f"{run_name}.log", "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] [{disease}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    log(f"run_name={run_name} config={args.config}")
    path_column = cfg["path_column"]
    device = torch.device("cuda:0")
    log(f"device={device}, cuda_count={torch.cuda.device_count()}, gpu={torch.cuda.get_device_name(0)}")

    train_subset = cfg.get("train_subset_n") or None
    train_ds = CFPSingleDiseaseDataset(cfg["train_csv"], disease, path_column,
                                       transform=build_train_transform(cfg["img_size"]),
                                       subset_n=train_subset)
    n_pos = int((train_ds.labels == 1).sum())
    n_neg = int((train_ds.labels == 0).sum())
    log(f"train_n={len(train_ds)} pos={n_pos} neg={n_neg} posrate={n_pos/len(train_ds):.4f}")
    weights = balanced_sampler_weights(train_ds.labels)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=cfg["num_workers"] > 0)

    val_feats, val_labels_np = load_val_cache(Path(cfg["val_features_cache"]), cfg, disease)
    val_feats = val_feats.to(device)
    trivial_baseline = float(val_labels_np.mean())
    log(f"val_n={len(val_labels_np)} val_pos={int(val_labels_np.sum())} "
        f"trivial_val_auprc={trivial_baseline:.4f}")

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"]).to(device)
    log(f"head_in_dim={head_in_dim(cfg['pool'])} pool={cfg['pool']}")

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]
    sanity_thr = cfg["first_epoch_sanity_val_auroc"]

    best_auprc, best_epoch, epochs_no_improve, global_step = -1.0, -1, 0, 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        backbone.eval()
        head.train()
        epoch_t0 = time.time()
        loss_sum, loss_n = 0.0, 0
        pos_seen, neg_seen = 0, 0

        autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)
        for imgs, lbls in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            pos_seen += int((lbls == 1).sum().item())
            neg_seen += int((lbls == 0).sum().item())

            lr_now = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg["lr"])
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                with torch.no_grad():
                    cls, mp = backbone.forward_dual(imgs)
                feats = pool_features(cls, mp, cfg["pool"]).float()
                logits = head(feats)
                loss = loss_fn(logits, lbls)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item()) * imgs.size(0)
            loss_n += imgs.size(0)
            global_step += 1

        train_loss = loss_sum / max(1, loss_n)

        head.eval()
        with torch.no_grad():
            chunks = [head(val_feats[s:s + cfg["batch_size"]])
                      for s in range(0, val_feats.size(0), cfg["batch_size"])]
            val_logits = torch.cat(chunks)
            v_loss = loss_fn(val_logits, torch.from_numpy(val_labels_np).to(device)).item()
            val_scores = torch.sigmoid(val_logits).cpu().numpy()

        m = compute_metrics(val_labels_np, val_scores)
        epoch_time = time.time() - epoch_t0
        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={v_loss:.4f} "
            f"val_auroc={m['auroc']:.4f} val_auprc={m['auprc']:.4f} lr={lr_now:.2e} "
            f"time={epoch_time:.0f}s pos={pos_seen} neg={neg_seen}")
        csv_logger.write({
            "epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_loss": f"{v_loss:.6f}",
            "val_auroc": f"{m['auroc']:.6f}", "val_auprc": f"{m['auprc']:.6f}",
            "lr": f"{lr_now:.6e}", "epoch_time_sec": f"{epoch_time:.2f}",
            "pos_seen_in_epoch": pos_seen, "neg_seen_in_epoch": neg_seen,
        })

        if epoch == 1 and m["auroc"] < sanity_thr:
            warn = (f"SANITY-GATE MISS [{disease}] run={run_name}: epoch-1 val_auroc="
                    f"{m['auroc']:.4f} < {sanity_thr} (continuing full {cfg['max_epochs']} epochs)")
            log("WARNING: " + warn)
            flags = PROJECT_ROOT / "notes" / "sanity_flags.md"
            flags.parent.mkdir(parents=True, exist_ok=True)
            with open(flags, "a") as f:
                f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {warn}\n")

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "val_auroc": m["auroc"], "val_auprc": m["auprc"]}
        torch.save(ckpt, run_dir / "last.pt")
        if m["auprc"] > best_auprc + cfg["min_delta"]:
            best_auprc, best_epoch, epochs_no_improve = m["auprc"], epoch, 0
            torch.save(ckpt, run_dir / "best.pt")
        else:
            epochs_no_improve += 1
        log(f"  [best so far: val_auprc={best_auprc:.4f} (trivial val AUPRC ~{trivial_baseline:.4f}; "
            f"epoch-1 gate val_auroc>={sanity_thr})]")
        if epochs_no_improve >= cfg["patience"]:
            log(f"early stop at epoch={epoch} (best epoch={best_epoch}, best_auprc={best_auprc:.4f})")
            break

    log(f"done. best_epoch={best_epoch} best_auprc={best_auprc:.4f}")
    stdout_log.close()


if __name__ == "__main__":
    main()
