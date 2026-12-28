from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import RNFLTDataset, check_source_dataset
from probe.model import build_resnet50
from probe.utils import (EpochCSVLogger, compute_metrics, make_run_name,
                         set_seed, snapshot_config)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_epochs", type=int, default=None, help="override (dry run)")
    ap.add_argument("--subset_n_train", type=int, default=None, help="dry-run subset")
    ap.add_argument("--subset_n_val", type=int, default=None, help="dry-run subset")
    return ap.parse_args()


def autocast_ctx(amp: bool):
    return (torch.cuda.amp.autocast(dtype=torch.float16) if amp
            else torch.cuda.amp.autocast(enabled=False))


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp):
    model.eval()
    logits_all, labels_all, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_ctx(amp):
            logit = model(x).squeeze(1)
            loss = criterion(logit, y)
        loss_sum += float(loss.item()) * len(y)
        n += len(y)
        logits_all.append(logit.float().cpu().numpy())
        labels_all.append(y.cpu().numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    probs = 1.0 / (1.0 + np.exp(-logits))
    m = compute_metrics(labels, probs)
    return loss_sum / n, m["auroc"], m["auprc"]


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.max_epochs is not None:
        cfg["max_epochs"] = args.max_epochs
    set_seed(cfg["seed"])

    for split in ("train_csv", "val_csv", "test_csv"):
        check_source_dataset(cfg[split], cfg["source_column"], cfg["expected_source_names"])
    print(f"source_dataset sanity check passed (expected={cfg['expected_source_names']})")

    device = torch.device("cuda:0")
    run_name = make_run_name("resnet", cfg["run_tag"])
    run_dir = Path(cfg["output_root"]) / run_name
    snapshot_config(cfg, run_dir)
    log_path = Path(cfg["log_root"]) / f"{run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "a")

    def log(msg):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    pc, lc = cfg["path_column"], cfg["label_column"]
    train_ds = RNFLTDataset(cfg["train_csv"], pc, lc, img_size=cfg["img_size"],
                            augment=True, hflip_prob=cfg["hflip_prob"],
                            affine=cfg.get("affine", False), degrees=cfg.get("degrees", 0.0),
                            translate=cfg.get("translate", 0.0), scale=cfg.get("scale", None),
                            noise_std=cfg.get("noise_std", 0.0),
                            intensity_scale=cfg.get("intensity_scale", 0.0),
                            subset_n=args.subset_n_train)
    val_ds = RNFLTDataset(cfg["val_csv"], pc, lc, img_size=cfg["img_size"],
                          augment=False, subset_n=args.subset_n_val)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)

    trivial_auprc = float(np.mean([float(v) for v in val_ds.df[lc].to_numpy()]))
    log(f"run={run_name}  train_n={len(train_ds)} val_n={len(val_ds)}  "
        f"val_trivial_auprc(pos_rate)={trivial_auprc:.4f}")

    model = build_resnet50(cfg["in_channels"], 1, cfg["imagenet_weights"]).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"resnet50 (ImageNet {cfg['imagenet_weights']}); trainable params={n_train:,}; "
        f"conv1={model.conv1}; fc={model.fc}")

    optimizer = AdamW(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["adam_betas"]),
                      weight_decay=cfg["weight_decay"])
    scheduler = StepLR(optimizer, step_size=cfg["step_size"], gamma=cfg["gamma"])
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])
    logger = EpochCSVLogger(run_dir / "train_log.csv")

    best_auprc = -1.0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        t0 = time.time()
        losses = []
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(cfg["amp"]):
                logit = model(x).squeeze(1)
                loss = criterion(logit, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
        scheduler.step()

        train_loss = float(np.mean(losses))
        val_loss, val_auroc, val_auprc = evaluate(model, val_loader, criterion, device, cfg["amp"])
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        logger.write({"epoch": epoch, "train_loss": round(train_loss, 6),
                      "val_loss": round(val_loss, 6), "val_auroc": round(val_auroc, 6),
                      "val_auprc": round(val_auprc, 6), "lr": lr_now,
                      "epoch_time_sec": round(dt, 1)})

        torch.save({"epoch": epoch, "model_state": model.state_dict(),
                    "val_auprc": val_auprc, "val_auroc": val_auroc}, run_dir / "last.pt")
        is_best = val_auprc > best_auprc
        if is_best:
            best_auprc = val_auprc
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_auprc": val_auprc, "val_auroc": val_auroc}, run_dir / "best.pt")
        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_auroc={val_auroc:.4f} val_auprc={val_auprc:.4f} lr={lr_now:.1e} time={dt:.0f}s"
            f"  [best so far: val_auprc={best_auprc:.4f} (trivial {trivial_auprc:.3f})]"
            f"{'  *' if is_best else ''}")

    log(f"done. best val_auprc={best_auprc:.4f} -> {run_dir/'best.pt'}")
    log_fh.close()


if __name__ == "__main__":
    main()
