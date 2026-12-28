from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import (MultiDiseaseDataset, build_eval_transform, build_train_transform,
                           compute_pos_weight_per_target, positive_rate_per_target)
from probe.model import MultiDiseaseProbe, build_backbone
from probe.sampler import build_balanced_sampler
from probe.utils import (EpochCSVLogger, make_generator, mean_ignore_none, per_target_metrics,
                         set_seed, snapshot_config)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--imbalance", choices=["posweight", "balanced"], default=None,
                    help="override config['imbalance']")
    ap.add_argument("--run-name", dest="run_name", default=None, help="override config run name")
    return ap.parse_args()


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, targets, device, criterion_val):
    model.eval()
    all_logits, all_labels = [], []
    val_loss_sum, n_batches = 0.0, 0
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        val_loss_sum += float(criterion_val(logits, lbls.to(device)))
        n_batches += 1
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(lbls.numpy())
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    probs = 1.0 / (1.0 + np.exp(-logits))
    metrics = per_target_metrics(labels, probs, targets)
    val_loss = val_loss_sum / max(1, n_batches)
    return metrics, val_loss


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.imbalance:
        cfg["imbalance"] = args.imbalance
    run_name = args.run_name or cfg.get("run_name") or cfg["run_tag"]
    cfg["run_name"] = run_name
    assert cfg["imbalance"] in ("posweight", "balanced")

    set_seed(cfg["seed"])
    gen = make_generator(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    targets = list(cfg["targets"])
    T = len(targets)
    run_dir = Path(cfg["output_root"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_config(cfg, run_dir)

    train_ds = MultiDiseaseDataset(cfg["train_csv"], targets, cfg["path_column"],
                                   transform=build_train_transform(cfg["img_size"]))
    val_ds = MultiDiseaseDataset(cfg["val_csv"], targets, cfg["path_column"],
                                 transform=build_eval_transform(cfg["img_size"]))

    pos_rate_train = positive_rate_per_target(cfg["train_csv"], targets)
    pos_rate_val = positive_rate_per_target(cfg["val_csv"], targets)

    if cfg["imbalance"] == "posweight":
        pw = compute_pos_weight_per_target(cfg["train_csv"], targets)
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                                  generator=gen, num_workers=cfg["num_workers"], pin_memory=True,
                                  drop_last=False, persistent_workers=cfg["num_workers"] > 0)
    else:
        pos_weight = None
        sampler = build_balanced_sampler(train_ds.targets, gen)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
                                  num_workers=cfg["num_workers"], pin_memory=True,
                                  drop_last=False, persistent_workers=cfg["num_workers"] > 0)

    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    model = MultiDiseaseProbe(backbone, num_targets=T, pool=cfg["pool"],
                              hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"],
                              amp=cfg["amp"]).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_val = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg["max_epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch

    n_frozen = sum(p.numel() for p in model.backbone.parameters() if not p.requires_grad)
    n_grad_bb = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    n_head = sum(p.numel() for p in model.head.parameters())
    if device.type == "cuda":
        gpu_idx = device.index if device.index is not None else torch.cuda.current_device()
        free_b, total_b = torch.cuda.mem_get_info(gpu_idx)
    else:
        free_b, total_b = (0, 0)
    print("=" * 78)
    print(f"run_name={run_name}  imbalance={cfg['imbalance']}  seed={cfg['seed']}")
    print(f"config={cfg}")
    print(f"rows: train={len(train_ds)} val={len(val_ds)}")
    print(f"per-target train pos-rate (trivial AUPRC): "
          + " | ".join(f"{t}={pos_rate_train[i]:.4f}" for i, t in enumerate(targets)))
    if cfg["imbalance"] == "posweight":
        print("pos_weight (n_neg/n_pos): "
              + " | ".join(f"{t}={pw[i]:.2f}" for i, t in enumerate(targets)))
    else:
        print("balanced sampler in use (pos_weight=None)")
    print(f"params: backbone_frozen={n_frozen:,} backbone_trainable={n_grad_bb:,} head={n_head:,}")
    assert n_grad_bb == 0, "backbone must be fully frozen"
    if device.type == "cuda":
        print(f"GPU={torch.cuda.get_device_name(device)}  VRAM_free={free_b/1e9:.1f}GB "
              f"/ {total_b/1e9:.1f}GB")
    print("TASK: Multi-label binary classification: ERM, RVO, VID, RAO. Strict single-label "
          "data (each row has at most one target=1). RAO is pre-committed as no-signal-expected; "
          "do not interpret RAO metrics as primary.")
    print("=" * 78)

    header = (["epoch", "train_loss", "val_loss"]
              + [f"val_auprc_{t}" for t in targets] + ["val_auprc_mean"]
              + [f"val_auroc_{t}" for t in targets] + ["val_auroc_mean"]
              + ["lr", "epoch_time_sec"])
    logger = EpochCSVLogger(run_dir / "train_log.csv", header)

    best_mean_auprc, best_epoch, global_step = -1.0, -1, 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        model.backbone.eval()
        train_loss_sum, n_batches, last_lr = 0.0, 0, cfg["lr"]
        for imgs, lbls in train_loader:
            lr = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg["lr"])
            for g in optimizer.param_groups:
                g["lr"] = lr
            last_lr = lr
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            logits = model(imgs)
            loss = criterion(logits, lbls)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss)
            n_batches += 1
            global_step += 1
        train_loss = train_loss_sum / max(1, n_batches)

        metrics, val_loss = evaluate(model, val_loader, targets, device, criterion_val)
        auprcs = [metrics[t]["auprc"] for t in targets]
        aurocs = [metrics[t]["auroc"] for t in targets]
        mean_auprc = mean_ignore_none(auprcs)
        mean_auroc = mean_ignore_none(aurocs)
        dt = time.time() - t0

        row = {"epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_loss": f"{val_loss:.6f}",
               "val_auprc_mean": "" if mean_auprc is None else f"{mean_auprc:.6f}",
               "val_auroc_mean": "" if mean_auroc is None else f"{mean_auroc:.6f}",
               "lr": f"{last_lr:.6e}", "epoch_time_sec": f"{dt:.1f}"}
        for i, t in enumerate(targets):
            row[f"val_auprc_{t}"] = "" if auprcs[i] is None else f"{auprcs[i]:.6f}"
            row[f"val_auroc_{t}"] = "" if aurocs[i] is None else f"{aurocs[i]:.6f}"
        logger.write(row)

        def fmt(v):
            return "  nan" if v is None else f"{v:.3f}"
        if mean_auprc is not None and mean_auprc > best_mean_auprc:
            best_mean_auprc, best_epoch = mean_auprc, epoch
            torch.save({"head_state": model.head.state_dict(), "epoch": epoch, "cfg": cfg,
                        "val_auprc_mean": mean_auprc}, run_dir / "ckpt_best_meanAUPRC.pth")

        print(f"[epoch {epoch:02d}/{cfg['max_epochs']}] train_loss={train_loss:.3f} "
              f"val_loss={val_loss:.3f}")
        print("  AUPRC  " + " | ".join(
            f"{t}={fmt(auprcs[i])} (triv {pos_rate_val[i]:.3f})" for i, t in enumerate(targets)))
        print("  AUROC  " + " | ".join(f"{t}={fmt(aurocs[i])}" for i, t in enumerate(targets)))
        print(f"  mean AUPRC={fmt(mean_auprc)}  mean AUROC={fmt(mean_auroc)}  "
              f"(best mean AUPRC so far: {best_mean_auprc:.3f} @ ep{best_epoch:02d})")
        print(f"  lr={last_lr:.2e}  time={dt:.0f}s", flush=True)

    torch.save({"head_state": model.head.state_dict(), "epoch": cfg["max_epochs"], "cfg": cfg,
                "val_auprc_mean": mean_auprc}, run_dir / "ckpt_final.pth")
    print(f"saved ckpt_final.pth (epoch {cfg['max_epochs']}) and "
          f"ckpt_best_meanAUPRC.pth (epoch {best_epoch}, mean val AUPRC {best_mean_auprc:.4f})")


if __name__ == "__main__":
    main()
