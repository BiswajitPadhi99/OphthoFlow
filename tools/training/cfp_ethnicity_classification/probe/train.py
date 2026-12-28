from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CFPDataset, build_eval_transform, build_train_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import EpochCSVLogger, compute_metrics_multiclass, make_run_name, set_seed, snapshot_config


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
    project_root = Path(__file__).resolve().parent.parent
    notes_root = project_root / "notes"
    notes_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    cfg["_run_name"] = run_name
    snapshot_config(cfg, run_dir)

    csv_logger = EpochCSVLogger(run_dir / "train_log.csv")
    stdout_log_path = log_root / f"{run_name}.log"
    stdout_log = open(stdout_log_path, "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    log(f"run_name={run_name}")
    log(f"config={args.config}")

    label_column = cfg["label_column"]
    num_classes = int(cfg["num_classes"])
    class_names = cfg["class_names"]
    remap_offset = int(cfg["label_remap_offset"])
    device = torch.device("cuda:0")
    log(f"device={device}, cuda_count={torch.cuda.device_count()}, gpu={torch.cuda.get_device_name(0)}")

    train_subset = cfg.get("train_subset_n") or None
    val_subset = cfg.get("val_subset_n") or None

    train_ds = CFPDataset(cfg["train_csv"], label_column,
                          transform=build_train_transform(cfg["img_size"]),
                          subset_n=train_subset, remap_offset=remap_offset)
    val_ds = CFPDataset(cfg["val_csv"], label_column,
                        transform=build_eval_transform(cfg["img_size"]),
                        subset_n=val_subset, remap_offset=remap_offset)
    log(f"train_n={len(train_ds)} val_n={len(val_ds)} num_classes={num_classes}")

    train_labels = train_ds.labels()
    class_counts = np.bincount(train_labels, minlength=num_classes)
    if (class_counts == 0).any():
        raise ValueError(f"empty class in train: counts={class_counts.tolist()}")
    per_class_weight = 1.0 / class_counts
    sample_weights = per_class_weight[train_labels]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_ds), replacement=True)
    cw_str = "  ".join(f"{class_names[c]}={per_class_weight[c]:.3e}(n={int(class_counts[c])})"
                       for c in range(num_classes))
    log(f"sampler per-class weights: {cw_str}")
    log(f"sampler: WeightedRandomSampler num_samples={len(train_ds)} replacement=True "
        f"(expected ~1/{num_classes}={1.0/num_classes:.3f} of each class per batch)")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False,
                            persistent_workers=cfg["num_workers"] > 0)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), num_classes=num_classes,
                   hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
    log(f"head_in_dim={head_in_dim(cfg['pool'])}  pool={cfg['pool']}  out_dim={num_classes}")

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])

    log("caching val features ...")
    t0 = time.time()
    val_feats, val_labels = cache_val_features(backbone, val_loader, cfg["pool"], device, cfg["amp"])
    log(f"val_feats={tuple(val_feats.shape)} cached in {time.time()-t0:.1f}s")
    val_feats = val_feats.to(device)
    val_labels_np = val_labels.numpy().astype(int)
    val_labels_dev = torch.from_numpy(val_labels_np).long().to(device)

    val_majority_acc = float((val_labels_np == np.bincount(val_labels_np).argmax()).mean())
    log(f"val majority-class accuracy (trivial): {val_majority_acc:.4f}   "
        f"(random macro-F1 ≈ {1.0/num_classes:.3f}, sanity gate ≥ {cfg['first_epoch_sanity_val_macro_f1']:.2f})")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]

    best_macro_f1 = -1.0
    best_epoch = -1
    epochs_no_improve = 0
    global_step = 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        backbone.eval()
        head.train()
        epoch_t0 = time.time()
        loss_sum, loss_n = 0.0, 0
        samples_seen = np.zeros(num_classes, dtype=np.int64)

        autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)
        for imgs, lbls in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            samples_seen += np.bincount(lbls.cpu().numpy(), minlength=num_classes)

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
            v_loss = loss_fn(val_logits, val_labels_dev).item()
            val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()

        m = compute_metrics_multiclass(val_labels_np, val_probs, num_classes)
        recalls = m["recall_per_class"]
        epoch_time = time.time() - epoch_t0
        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={v_loss:.4f} "
            f"val_acc={m['accuracy']:.3f} val_bacc={m['balanced_accuracy']:.3f} "
            f"val_macro_f1={m['macro_f1']:.4f} val_micro_f1={m['micro_f1']:.3f} "
            f"val_auroc={m['auroc_macro_ovr']:.3f} val_auprc={m['auprc_macro_ovr']:.3f} "
            f"lr={lr_now:.2e} time={epoch_time:.0f}s")
        log("  per-class val recall: " +
            " ".join(f"{class_names[c]}={recalls[c]:.2f}" for c in range(num_classes)))
        log("  per-class samples seen: " +
            " ".join(f"{class_names[c]}={int(samples_seen[c])}" for c in range(num_classes)))

        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}", "val_loss": f"{v_loss:.6f}",
            "val_accuracy": f"{m['accuracy']:.6f}",
            "val_balanced_accuracy": f"{m['balanced_accuracy']:.6f}",
            "val_macro_f1": f"{m['macro_f1']:.6f}",
            "val_micro_f1": f"{m['micro_f1']:.6f}",
            "val_auroc_macro_ovr": f"{m['auroc_macro_ovr']:.6f}",
            "val_auprc_macro_ovr": f"{m['auprc_macro_ovr']:.6f}",
            "lr": f"{lr_now:.6e}", "epoch_time_sec": f"{epoch_time:.2f}",
        }
        for c in range(num_classes):
            row[f"val_recall_{class_names[c]}"] = f"{recalls[c]:.6f}"
            row[f"samples_seen_{class_names[c]}"] = int(samples_seen[c])
        csv_logger.write(row)

        if epoch == 1:
            gate = float(cfg["first_epoch_sanity_val_macro_f1"])
            if m["macro_f1"] < gate:
                msg = (f"SANITY GATE NOT CLEARED — val_macro_f1={m['macro_f1']:.4f} < {gate:.2f} "
                       f"at epoch 1. Possible setup issue (label remap? sampler weights? wrong CFP "
                       f"weights?), but continuing the full {cfg['max_epochs']}-epoch diagnostic run "
                       f"as designed.")
                log(msg)
                with open(notes_root / "sanity_flags.md", "a") as sf:
                    sf.write(f"- run={run_name}  epoch=1  val_macro_f1={m['macro_f1']:.4f}  "
                             f"gate={gate:.2f}  -> NOT CLEARED\n")
            else:
                log(f"sanity gate cleared (val_macro_f1={m['macro_f1']:.4f} >= {gate:.2f})")

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "val_macro_f1": m["macro_f1"], "val_metrics": m}
        torch.save(ckpt, run_dir / "last.pt")
        improved = m["macro_f1"] > best_macro_f1 + cfg["min_delta"]
        if improved:
            best_macro_f1 = m["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt, run_dir / "best.pt")
        else:
            epochs_no_improve += 1
        log(f"  [best so far: val_macro_f1={best_macro_f1:.4f}  "
            f"(random ≈ {1.0/num_classes:.3f}, trivial-majority acc ≈ {val_majority_acc:.3f}, "
            f"sanity gate ≥ {cfg['first_epoch_sanity_val_macro_f1']:.2f})]")
        if epochs_no_improve >= cfg["patience"]:
            log(f"early stop at epoch={epoch} (best epoch={best_epoch}, best_macro_f1={best_macro_f1:.4f})")
            break

    log(f"done. best_epoch={best_epoch} best_macro_f1={best_macro_f1:.4f}")
    stdout_log.close()


if __name__ == "__main__":
    main()
