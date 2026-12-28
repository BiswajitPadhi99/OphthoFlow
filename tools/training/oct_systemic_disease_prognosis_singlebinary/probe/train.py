from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import SingleDiseaseDataset, balanced_sample_weights, build_train_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import EpochCSVLogger, make_run_name, set_seed, snapshot_config


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    return ap.parse_args()


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


def load_val_cache(cache_root: Path, disease: str, cfg: dict, log):
    import json
    feats = torch.load(cache_root / "val_features.pt")
    labels_df = pd.read_csv(cache_root / "val_labels.csv")
    with open(cache_root / "val_features_metadata.json") as f:
        meta = json.load(f)

    if feats.shape[0] != len(labels_df):
        raise SystemExit(f"cache mismatch: features rows {feats.shape[0]} != labels rows {len(labels_df)}")
    if meta.get("subset_n") is not None:
        raise SystemExit(f"cache was a dry-run subset (subset_n={meta['subset_n']}); re-extract full val")
    for key in ("pool", "img_size", "weights_path"):
        if str(meta.get(key)) != str(cfg[key]):
            raise SystemExit(f"cache provenance mismatch on {key}: cache={meta.get(key)} cfg={cfg[key]}")
    if feats.shape[1] != head_in_dim(cfg["pool"]):
        raise SystemExit(f"cache feature dim {feats.shape[1]} != expected {head_in_dim(cfg['pool'])}")

    mask = labels_df[disease].notna().to_numpy()
    y = labels_df.loc[mask, disease].to_numpy().astype(np.int64)
    feats_d = feats[torch.from_numpy(mask)]
    log(f"val cache: {feats.shape[0]} rows -> {feats_d.shape[0]} non-NaN for {disease} "
        f"(pos={int((y == 1).sum())}, neg={int((y == 0).sum())})")
    return feats_d.float(), y


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])

    disease = cfg["disease"]
    path_column = cfg["path_column"]
    pool = cfg["pool"]

    run_name = make_run_name(cfg["run_tag"])
    out_root = Path(cfg["output_root"])
    log_root = Path(cfg["log_root"])
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    cfg["_run_name"] = run_name
    snapshot_config(cfg, run_dir)

    header = ["epoch", "train_loss", "val_loss", "val_auroc", "val_auprc",
              "lr", "epoch_time_sec", "pos_seen_in_epoch", "neg_seen_in_epoch"]
    csv_logger = EpochCSVLogger(run_dir / "train_log.csv", header)
    stdout_log = open(log_root / f"{run_name}.log", "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    log(f"run_name={run_name}  disease={disease}  config={args.config}")
    device = torch.device("cuda:0")
    log(f"device={device} cuda_count={torch.cuda.device_count()} gpu={torch.cuda.get_device_name(0)}")

    train_subset = cfg.get("train_subset_n") or None
    train_ds = SingleDiseaseDataset(cfg["train_csv"], disease, path_column,
                                    transform=build_train_transform(cfg["img_size"]),
                                    subset_n=train_subset)
    n_pos = int((train_ds.labels == 1).sum())
    n_neg = int((train_ds.labels == 0).sum())
    log(f"train_n={len(train_ds)} pos={n_pos} neg={n_neg} pos_rate={n_pos/len(train_ds):.4%}")
    weights = balanced_sample_weights(train_ds.labels)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=cfg["num_workers"] > 0)

    val_feats, val_y = load_val_cache(Path(cfg["val_features_cache"]), disease, cfg, log)
    val_feats = val_feats.to(device)
    val_y_t = torch.from_numpy(val_y.astype(np.float32)).to(device)
    trivial_auprc = float((val_y == 1).mean())
    log(f"val trivial AUPRC (val pos rate) ~ {trivial_auprc:.4f}")

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(pool), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"], num_outputs=int(cfg["num_outputs"])).to(device)
    log(f"head_in_dim={head_in_dim(pool)} pool={pool} num_outputs={cfg['num_outputs']}")

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])
    loss_fn = torch.nn.BCEWithLogitsLoss()

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]
    sanity_thr = float(cfg.get("first_epoch_sanity_val_auroc", 0.55))

    best_auprc, best_epoch, epochs_no_improve, global_step = -1.0, -1, 0, 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        backbone.eval()
        head.train()
        epoch_t0 = time.time()
        loss_sum, loss_n, pos_seen, neg_seen = 0.0, 0, 0, 0

        autocast_ctx = (torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"]
                        else torch.cuda.amp.autocast(enabled=False))
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            pos_seen += int((labels == 1).sum().item())
            neg_seen += int((labels == 0).sum().item())

            lr_now = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg["lr"])
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                with torch.no_grad():
                    cls, mp = backbone.forward_dual(imgs)
                feats = pool_features(cls, mp, pool).float()
                logits = head(feats).squeeze(-1)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item()) * imgs.size(0)
            loss_n += imgs.size(0)
            global_step += 1

        train_loss = loss_sum / max(1, loss_n)

        head.eval()
        with torch.no_grad():
            chunks = []
            for start in range(0, val_feats.size(0), cfg["batch_size"]):
                chunks.append(head(val_feats[start:start + cfg["batch_size"]]).squeeze(-1))
            val_logits = torch.cat(chunks)
            v_loss = float(loss_fn(val_logits, val_y_t))
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_auroc = float(roc_auc_score(val_y, val_probs))
        val_auprc = float(average_precision_score(val_y, val_probs))
        epoch_time = time.time() - epoch_t0

        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={v_loss:.4f} "
            f"val_auroc={val_auroc:.4f} val_auprc={val_auprc:.4f} lr={lr_now:.2e} "
            f"time={epoch_time:.0f}s pos_seen={pos_seen} neg_seen={neg_seen}")

        if epoch == 1 and val_auroc < sanity_thr:
            msg = (f"first-epoch val_auroc={val_auroc:.4f} < {sanity_thr} sanity gate "
                   f"(advisory, non-blocking — continuing diagnostic run)")
            log("  SANITY-FLAG: " + msg)
            flag_path = Path(cfg["output_root"]).parent / "notes" / "sanity_flags.md"
            try:
                with open(flag_path, "a") as f:
                    f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} run={run_name} disease={disease} epoch=1 {msg}\n")
            except Exception:
                pass

        csv_logger.write({
            "epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_loss": f"{v_loss:.6f}",
            "val_auroc": f"{val_auroc:.6f}", "val_auprc": f"{val_auprc:.6f}",
            "lr": f"{lr_now:.6e}", "epoch_time_sec": f"{epoch_time:.2f}",
            "pos_seen_in_epoch": pos_seen, "neg_seen_in_epoch": neg_seen,
        })

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "disease": disease, "val_auroc": val_auroc, "val_auprc": val_auprc}
        torch.save(ckpt, run_dir / "last.pt")
        if val_auprc > best_auprc + cfg["min_delta"]:
            best_auprc, best_epoch, epochs_no_improve = val_auprc, epoch, 0
            torch.save(ckpt, run_dir / "best.pt")
        else:
            epochs_no_improve += 1
        log(f"  [best so far: val_auprc={best_auprc:.4f} @epoch{best_epoch}  (trivial ~ {trivial_auprc:.4f})]")
        if epochs_no_improve >= cfg["patience"]:
            log(f"early stop at epoch={epoch} (best epoch={best_epoch}, best_auprc={best_auprc:.4f})")
            break

    log(f"done. disease={disease} best_epoch={best_epoch} best_val_auprc={best_auprc:.4f}")
    stdout_log.close()


if __name__ == "__main__":
    main()
