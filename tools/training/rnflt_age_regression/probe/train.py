from __future__ import annotations

import argparse
import csv as csvmod
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import RNFLTDataset, check_source_dataset
from probe.model import build_resnet50
from probe.utils import make_run_name, set_seed, snapshot_config

MONITOR_DIR = {"auroc": "max", "auprc": "max", "macro_f1": "max",
               "accuracy": "max", "mae": "min"}
METRIC_COLS = {"binary": ["val_auroc", "val_auprc"],
               "multiclass": ["val_macro_f1", "val_accuracy", "val_macro_auroc"],
               "regression": ["val_mae", "val_rmse"]}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--subset_n_train", type=int, default=None)
    ap.add_argument("--subset_n_val", type=int, default=None)
    return ap.parse_args()


def build_loss(cfg):
    tt = cfg["task_type"]
    if tt == "binary":
        return nn.BCEWithLogitsLoss()
    if tt == "multiclass":
        return nn.CrossEntropyLoss()
    if cfg.get("loss_type", "huber") == "huber":
        return nn.SmoothL1Loss(beta=float(cfg.get("huber_beta", 1.0)))
    return nn.MSELoss()


@torch.no_grad()
def evaluate(model, loader, crit, cfg, device, tmean, tstd):
    tt = cfg["task_type"]
    model.eval()
    outs, ys, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = model(x)
        if tt == "multiclass":
            yt = y.to(device).long()
            loss = crit(out, yt)
            outs.append(out.float().cpu().numpy())
        else:
            pred = out.squeeze(1)
            yt = ((y.to(device).float() - tmean) / tstd) if tt == "regression" else y.to(device).float()
            loss = crit(pred, yt)
            outs.append(pred.float().cpu().numpy())
        loss_sum += float(loss.item()) * len(y)
        n += len(y)
        ys.append(y.numpy())
    out = np.concatenate(outs)
    y = np.concatenate(ys)
    vloss = loss_sum / n
    m = {}
    if tt == "binary":
        p = 1.0 / (1.0 + np.exp(-out))
        m["auroc"] = float(roc_auc_score(y, p))
        m["auprc"] = float(average_precision_score(y, p))
    elif tt == "multiclass":
        e = np.exp(out - out.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        pred = p.argmax(axis=1)
        m["macro_f1"] = float(f1_score(y, pred, average="macro"))
        m["accuracy"] = float(accuracy_score(y, pred))
        try:
            m["macro_auroc"] = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
        except ValueError:
            m["macro_auroc"] = float("nan")
    else:
        pred_age = out * float(tstd) + float(tmean)
        err = pred_age - y
        m["mae"] = float(np.mean(np.abs(err)))
        m["rmse"] = float(np.sqrt(np.mean(err ** 2)))
    return vloss, m


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.max_epochs is not None:
        cfg["max_epochs"] = args.max_epochs
    set_seed(cfg["seed"])
    tt = cfg["task_type"]

    for split in ("train_csv", "val_csv", "test_csv"):
        check_source_dataset(cfg[split], cfg["source_column"], cfg["expected_source_names"])
    print(f"source_dataset sanity check passed (expected={cfg['expected_source_names']})")

    device = torch.device("cuda:0")
    pc, lc = cfg["path_column"], cfg["label_column"]

    if tt == "regression":
        tr_y = pd.read_csv(cfg["train_csv"])[lc].to_numpy(dtype=float)
        cfg["target_mean"] = float(tr_y.mean())
        cfg["target_std"] = float(tr_y.std())
    tmean = float(cfg.get("target_mean", 0.0))
    tstd = float(cfg.get("target_std", 1.0))

    run_name = make_run_name("resnet", cfg["run_tag"])
    run_dir = Path(cfg["output_root"]) / run_name
    snapshot_config(cfg, run_dir)
    log_path = Path(cfg["log_root"]) / f"{run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "a")

    def log(msg):
        print(msg, flush=True)
        log_fh.write(msg + "\n"); log_fh.flush()

    label_long = (tt == "multiclass")
    train_ds = RNFLTDataset(cfg["train_csv"], pc, lc, img_size=cfg["img_size"],
                            augment=True, hflip_prob=cfg["hflip_prob"],
                            affine=cfg.get("affine", False), degrees=cfg.get("degrees", 0.0),
                            translate=cfg.get("translate", 0.0), scale=cfg.get("scale", None),
                            noise_std=cfg.get("noise_std", 0.0),
                            intensity_scale=cfg.get("intensity_scale", 0.0),
                            label_long=label_long, subset_n=args.subset_n_train)
    val_ds = RNFLTDataset(cfg["val_csv"], pc, lc, img_size=cfg["img_size"],
                          augment=False, label_long=label_long, subset_n=args.subset_n_val)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)
    log(f"run={run_name} task={tt} train_n={len(train_ds)} val_n={len(val_ds)}"
        + (f" target_mean={tmean:.3f} target_std={tstd:.3f}" if tt == "regression" else ""))

    model = build_resnet50(cfg["in_channels"], cfg["num_classes"], cfg["imagenet_weights"]).to(device)
    log(f"resnet50 (ImageNet {cfg['imagenet_weights']}) num_classes={cfg['num_classes']}; "
        f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}; conv1={model.conv1}")

    optimizer = AdamW(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["adam_betas"]),
                      weight_decay=cfg["weight_decay"])
    scheduler = StepLR(optimizer, step_size=cfg["step_size"], gamma=cfg["gamma"])
    criterion = build_loss(cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])

    monitor = cfg["monitor"]
    direction = MONITOR_DIR[monitor]
    best = -np.inf if direction == "max" else np.inf

    metric_cols = METRIC_COLS[tt]
    header = ["epoch", "train_loss", "val_loss", *metric_cols, "lr", "epoch_time_sec"]
    csv_path = run_dir / "train_log.csv"
    with open(csv_path, "w", newline="") as f:
        csvmod.writer(f).writerow(header)

    def amp_ctx():
        return (torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"]
                else torch.cuda.amp.autocast(enabled=False))

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        t0 = time.time()
        losses = []
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                out = model(x)
                if tt == "multiclass":
                    loss = criterion(out, y.to(device).long())
                else:
                    pred = out.squeeze(1)
                    yt = ((y.to(device).float() - tmean) / tstd) if tt == "regression" else y.to(device).float()
                    loss = criterion(pred, yt)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
        scheduler.step()

        train_loss = float(np.mean(losses))
        val_loss, m = evaluate(model, val_loader, criterion, cfg, device, tmean, tstd)
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        row = {"epoch": epoch, "train_loss": round(train_loss, 6),
               "val_loss": round(val_loss, 6), "lr": lr_now, "epoch_time_sec": round(dt, 1)}
        for col in metric_cols:
            row[col] = round(m[col.replace("val_", "")], 6)
        with open(csv_path, "a", newline="") as f:
            csvmod.writer(f).writerow([row.get(c, "") for c in header])

        cur = m[monitor]
        is_best = (cur > best) if direction == "max" else (cur < best)
        ckpt = {"epoch": epoch, "model_state": model.state_dict(), "metrics": m,
                "target_mean": tmean, "target_std": tstd}
        torch.save(ckpt, run_dir / "last.pt")
        if is_best:
            best = cur
            torch.save(ckpt, run_dir / "best.pt")
        mstr = " ".join(f"{k}={v:.4f}" for k, v in m.items())
        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} {mstr} "
            f"lr={lr_now:.1e} time={dt:.0f}s  [best {monitor}={best:.4f}]{'  *' if is_best else ''}")

    log(f"done. best val {monitor}={best:.4f} -> {run_dir/'best.pt'}")
    log_fh.close()


if __name__ == "__main__":
    main()
