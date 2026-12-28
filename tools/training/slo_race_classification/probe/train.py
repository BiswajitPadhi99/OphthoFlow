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
from probe.dataset import EthnicityDataset, build_eval_transform, build_train_transform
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

    label_column = cfg["label_column"]
    num_classes = int(cfg["num_classes"])
    class_names = cfg.get("class_names", [str(i) for i in range(num_classes)])
    remap_offset = int(cfg.get("label_remap_offset", 0))

    header = (["epoch", "train_loss", "val_loss", "val_accuracy", "val_balanced_accuracy",
               "val_macro_f1", "val_micro_f1", "val_auroc_macro_ovr", "val_auprc_macro_ovr"]
              + [f"val_recall_{n}" for n in class_names]
              + ["lr", "epoch_time_sec"]
              + [f"samples_seen_{n}" for n in class_names])
    csv_logger = EpochCSVLogger(run_dir / "train_log.csv", header)
    stdout_log_path = log_root / f"{run_name}.log"
    stdout_log = open(stdout_log_path, "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    log(f"run_name={run_name}")
    log(f"config={args.config}")

    device = torch.device("cuda:0")
    log(f"device={device}, cuda_count={torch.cuda.device_count()}, gpu={torch.cuda.get_device_name(0)}")

    train_subset = cfg.get("train_subset_n") or None
    val_subset = cfg.get("val_subset_n") or None

    train_ds = EthnicityDataset(cfg["train_csv"], label_column,
                                transform=build_train_transform(cfg["img_size"]),
                                label_remap_offset=remap_offset, subset_n=train_subset, seed=cfg["seed"])
    val_ds = EthnicityDataset(cfg["val_csv"], label_column,
                              transform=build_eval_transform(cfg["img_size"]),
                              label_remap_offset=remap_offset, subset_n=val_subset, seed=cfg["seed"])
    log(f"train_n={len(train_ds)} val_n={len(val_ds)} num_classes={num_classes}")

    counts = train_ds.class_counts(num_classes)
    w_str = "  ".join(f"{class_names[c]}={1.0 / counts[c]:.3e}(n={counts[c]})"
                      if counts[c] > 0 else f"{class_names[c]}=NA(n=0)" for c in range(num_classes))
    log(f"sampler per-class weights: {w_str}")
    sampler_gen = torch.Generator()
    sampler_gen.manual_seed(cfg["seed"])
    train_sampler = WeightedRandomSampler(train_ds.sampler_weights(),
                                          num_samples=len(train_ds), replacement=True,
                                          generator=sampler_gen)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=train_sampler,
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

    random_macro_f1 = 1.0 / num_classes
    val_majority_acc = float((val_labels_np == np.bincount(val_labels_np).argmax()).mean())
    log(f"val majority-class accuracy (trivial): {val_majority_acc:.4f}   "
        f"(random macro-F1 ≈ {random_macro_f1:.3f}, sanity gate ≥ {cfg['first_epoch_sanity_val_macro_f1']:.2f})")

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
        seen = torch.zeros(num_classes, dtype=torch.long)

        autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)
        for imgs, lbls in train_loader:
            seen += torch.bincount(lbls, minlength=num_classes)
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
            v_loss = loss_fn(val_logits, val_labels_dev).item()
            val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()

        m = compute_metrics_multiclass(val_labels_np, val_probs, num_classes)
        epoch_time = time.time() - epoch_t0
        recall_str = " ".join(f"{class_names[c][:3]}={m['per_class_recall'][c]:.2f}" for c in range(num_classes))
        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={v_loss:.4f} "
            f"val_acc={m['accuracy']:.3f} val_bacc={m['balanced_accuracy']:.3f} "
            f"val_macro_f1={m['macro_f1']:.4f} val_micro_f1={m['micro_f1']:.3f} "
            f"val_auroc={m['auroc_macro_ovr']:.3f} val_auprc={m['auprc_macro_ovr']:.3f} "
            f"lr={lr_now:.2e} time={epoch_time:.0f}s")
        log(f"  per-class recall: {recall_str}")
        log(f"  samples_seen: " + " ".join(f"{class_names[c][:3]}={int(seen[c])}" for c in range(num_classes))
            + f"  (balanced target ≈ {len(train_ds)//num_classes})")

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
        for c, name in enumerate(class_names):
            row[f"val_recall_{name}"] = f"{m['per_class_recall'][c]:.6f}"
            row[f"samples_seen_{name}"] = int(seen[c])
        csv_logger.write(row)

        if epoch == 1:
            gate = float(cfg["first_epoch_sanity_val_macro_f1"])
            if m["macro_f1"] < gate:
                msg = (f"SANITY GATE NOT CLEARED — val_macro_f1={m['macro_f1']:.4f} < {gate:.2f} "
                       f"at epoch 1. Possible setup issue, but continuing the full "
                       f"{cfg['max_epochs']}-epoch diagnostic run as designed.")
                log(msg)
                with open(notes_root / "sanity_flags.md", "a") as sf:
                    sf.write(f"- run={run_name}  epoch=1  val_macro_f1={m['macro_f1']:.4f}  gate={gate:.2f}  -> NOT CLEARED\n")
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
            f"(random ≈ {random_macro_f1:.3f}, sanity gate ≥ {cfg['first_epoch_sanity_val_macro_f1']:.2f}, "
            f"trivial-majority acc ≈ {val_majority_acc:.3f})]")
        if epochs_no_improve >= cfg["patience"]:
            log(f"early stop at epoch={epoch} (best epoch={best_epoch}, best_macro_f1={best_macro_f1:.4f})")
            break

    log(f"done. best_epoch={best_epoch} best_macro_f1={best_macro_f1:.4f}")
    stdout_log.close()


if __name__ == "__main__":
    main()
