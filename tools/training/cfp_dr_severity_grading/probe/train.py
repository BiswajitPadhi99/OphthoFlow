from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CFPDataset, build_eval_transform, build_train_transform
from probe.losses import class_balanced_focal_loss
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import (EpochCSVLogger, compute_class_weights, compute_multiclass_metrics,
                         make_run_name, per_source_qwk, set_seed, snapshot_config)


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


@torch.no_grad()
def cache_val_features(backbone: torch.nn.Module, loader: DataLoader, pool: str,
                       device: torch.device, amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
    backbone.eval()
    feats, labels = [], []
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
        f = pool_features(cls, mp, pool).float().cpu()
        feats.append(f)
        labels.append(lbls)
    return torch.cat(feats), torch.cat(labels)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    run_name = make_run_name(cfg["pool"], cfg["run_tag"])
    out_root = Path(cfg["output_root"])
    log_root = Path(cfg["log_root"])
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    cfg["_run_name"] = run_name
    snapshot_config(cfg, run_dir)

    label_column = cfg["label_column"]
    path_column = cfg["path_column"]
    source_column = cfg["source_column"]
    num_classes = int(cfg["num_classes"])

    discovered = sorted(
        pd.read_csv(cfg["train_csv"], usecols=[source_column])[source_column].unique())
    expected = sorted(cfg["expected_source_names"])
    if discovered != expected:
        raise SystemExit(f"source name mismatch: discovered {discovered} "
                         f"!= expected {expected}")
    source_names = discovered

    csv_header = (["epoch", "train_loss", "val_loss", "val_qwk", "val_macro_f1", "val_accuracy"]
                  + [f"val_qwk_{s}" for s in source_names]
                  + ["lr", "epoch_time_sec"])
    csv_logger = EpochCSVLogger(run_dir / "train_log.csv", csv_header)
    stdout_log_path = log_root / f"{run_name}.log"
    stdout_log = open(stdout_log_path, "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    log(f"run_name={run_name}")
    log(f"config={args.config}")
    log(f"source_names (discovered)={source_names}")

    device = torch.device("cuda:0")
    log(f"device={device}, cuda_count={torch.cuda.device_count()}, gpu={torch.cuda.get_device_name(0)}")

    train_subset = cfg.get("train_subset_n") or None
    val_subset = cfg.get("val_subset_n") or None

    train_ds = CFPDataset(cfg["train_csv"], label_column, path_column,
                          transform=build_train_transform(cfg["img_size"]), subset_n=train_subset)
    val_ds = CFPDataset(cfg["val_csv"], label_column, path_column,
                        transform=build_eval_transform(cfg["img_size"]), subset_n=val_subset)
    log(f"train_n={len(train_ds)} val_n={len(val_ds)}")

    val_sources = val_ds.df[source_column].to_numpy()

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False,
                            persistent_workers=cfg["num_workers"] > 0)

    class_weights = compute_class_weights(cfg["train_csv"], label_column, num_classes)
    log("class weights (inverse-frequency): "
        + "  ".join(f"c{c}={w:.4f}" for c, w in enumerate(class_weights)))
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    loss_type = cfg["loss_type"]
    if loss_type == "weighted_ce":
        log("loss_type=weighted_ce")
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_t)
    elif loss_type == "cb_focal":
        focal_gamma = float(cfg["focal_gamma"])
        log(f"loss_type=cb_focal  gamma={focal_gamma}  alpha=class_weights")

        def loss_fn(logits, targets):
            return class_balanced_focal_loss(logits, targets, class_weights_t, focal_gamma)
    else:
        raise SystemExit(f"unknown loss_type: {loss_type!r}")

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"], num_classes=num_classes).to(device)
    log(f"head_in_dim={head_in_dim(cfg['pool'])}  pool={cfg['pool']}  num_classes={num_classes}")

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])

    log("caching val features ...")
    t0 = time.time()
    val_feats, val_labels = cache_val_features(backbone, val_loader, cfg["pool"], device, cfg["amp"])
    log(f"val_feats={tuple(val_feats.shape)} cached in {time.time()-t0:.1f}s")
    val_feats = val_feats.to(device)
    val_labels_np = val_labels.numpy()
    val_labels_t = val_labels.to(device)
    log("trivial baseline reminder: QWK = 0.000 for always-majority-class predictions")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]

    best_qwk = -2.0
    best_epoch = -1
    epochs_no_improve = 0
    global_step = 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        backbone.eval()
        head.train()
        epoch_t0 = time.time()
        loss_sum, loss_n = 0.0, 0

        autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)
        for imgs, lbls in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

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
            chunks = []
            for start in range(0, val_feats.size(0), cfg["batch_size"]):
                chunks.append(head(val_feats[start:start + cfg["batch_size"]]))
            val_logits = torch.cat(chunks)
            v_loss = float(loss_fn(val_logits, val_labels_t))
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()

        m = compute_multiclass_metrics(val_labels_np, val_preds, num_classes)
        ps_qwk = per_source_qwk(val_labels_np, val_preds, val_sources, source_names, num_classes)
        epoch_time = time.time() - epoch_t0

        def fmt(v):
            return f"{v:.3f}" if v is not None else "n/a"
        ps_str = "  ".join(f"{s}={fmt(ps_qwk[s])}" for s in source_names)
        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={v_loss:.4f} "
            f"val_qwk={m['qwk']:.3f} val_macro_f1={m['macro_f1']:.3f} "
            f"val_acc={m['accuracy']:.3f} lr={lr_now:.2e} time={epoch_time:.0f}s")
        log(f"  per-source val_qwk: {ps_str}")

        row = {
            "epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_loss": f"{v_loss:.6f}",
            "val_qwk": f"{m['qwk']:.6f}", "val_macro_f1": f"{m['macro_f1']:.6f}",
            "val_accuracy": f"{m['accuracy']:.6f}",
            "lr": f"{lr_now:.6e}", "epoch_time_sec": f"{epoch_time:.2f}",
        }
        for s in source_names:
            row[f"val_qwk_{s}"] = f"{ps_qwk[s]:.6f}" if ps_qwk[s] is not None else ""
        csv_logger.write(row)

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "val_qwk": m["qwk"], "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"]}
        torch.save(ckpt, run_dir / "last.pt")
        improved = m["qwk"] > best_qwk + cfg["min_delta"]
        if improved:
            best_qwk = m["qwk"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt, run_dir / "best.pt")
        else:
            epochs_no_improve += 1
        log(f"  [best so far: combined val_qwk={best_qwk:.4f}  "
            f"(QWK=0 means majority-class predictions)]")
        if epochs_no_improve >= cfg["patience"]:
            log(f"early stop at epoch={epoch} (best epoch={best_epoch}, best_qwk={best_qwk:.4f})")
            break

    log(f"done. best_epoch={best_epoch} best_qwk={best_qwk:.4f}")
    stdout_log.close()


if __name__ == "__main__":
    main()
