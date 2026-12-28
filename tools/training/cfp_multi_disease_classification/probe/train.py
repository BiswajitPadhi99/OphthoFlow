from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import (MultiDiseaseDataset, build_eval_transform, build_train_transform,
                           compute_pos_weight_per_target, positive_rate_per_target)
from probe.loss import masked_bce_with_logits
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.sampler import build_balanced_sampler
from probe.utils import (EpochCSVLogger, make_generator, mean_ignore_none, per_target_metrics,
                         set_seed, snapshot_config)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--imbalance", choices=["posweight", "balanced"], default=None,
                    help="override config['imbalance']")
    ap.add_argument("--run-name", dest="run_name", default=None, help="override config['run_name']")
    return ap.parse_args()


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def cache_val_features(backbone, loader, pool, device, amp):
    backbone.eval()
    feats, labels = [], []
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
        feats.append(pool_features(cls, mp, pool).float().cpu())
        labels.append(lbls)
    return torch.cat(feats), torch.cat(labels)


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.imbalance:
        cfg["imbalance"] = args.imbalance
    if args.run_name:
        cfg["run_name"] = args.run_name
    assert cfg["imbalance"] in ("posweight", "balanced")

    set_seed(cfg["seed"])
    gen = make_generator(cfg["seed"])

    targets = list(cfg["targets"])
    T = len(targets)
    source_column = cfg["source_column"]
    source_names = list(cfg["source_names"])

    run_dir = Path(cfg["output_root"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_config(cfg, run_dir)

    stdout_log = open(run_dir / "stdout.log", "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    device = torch.device("cuda:0")

    train_subset = cfg.get("train_subset_n") or None
    val_subset = cfg.get("val_subset_n") or None
    train_ds = MultiDiseaseDataset(cfg["train_csv"], targets, cfg["path_column"],
                                   transform=build_train_transform(cfg["img_size"]), subset_n=train_subset)
    val_ds = MultiDiseaseDataset(cfg["val_csv"], targets, cfg["path_column"],
                                 transform=build_eval_transform(cfg["img_size"]), subset_n=val_subset)
    val_sources = val_ds.df[source_column].to_numpy()

    pos_rate_train = positive_rate_per_target(cfg["train_csv"], targets)
    pw_np = compute_pos_weight_per_target(cfg["train_csv"], targets)
    if cfg["imbalance"] == "posweight":
        pos_weight = torch.tensor(pw_np, dtype=torch.float32, device=device)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=gen,
                                  num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                                  persistent_workers=cfg["num_workers"] > 0)
    else:
        pos_weight = None
        sampler = build_balanced_sampler(train_ds.targets, gen)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
                                  num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                                  persistent_workers=cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False,
                            persistent_workers=cfg["num_workers"] > 0)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"], img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), num_targets=T, hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])

    n_frozen = sum(p.numel() for p in backbone.parameters() if not p.requires_grad)
    n_grad_bb = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    n_head = sum(p.numel() for p in head.parameters())
    free_b, total_b = torch.cuda.mem_get_info(device)
    log("=" * 60)
    log(f"run_name={cfg['run_name']}  imbalance={cfg['imbalance']}  seed={cfg['seed']}")
    log(f"config={args.config}")
    log(f"device={torch.cuda.get_device_name(0)}  VRAM free={free_b/1e9:.1f}/{total_b/1e9:.1f} GB")
    log(f"train_n={len(train_ds)} val_n={len(val_ds)} pool={cfg['pool']} head_in_dim={head_in_dim(cfg['pool'])}")
    log(f"backbone frozen params={n_frozen:,} (trainable in backbone={n_grad_bb})  head trainable params={n_head:,}")
    assert n_grad_bb == 0, "backbone is not fully frozen!"
    for i, t in enumerate(targets):
        log(f"  {t}: train pos_rate(trivial AUPRC)={pos_rate_train[i]:.4f}  pos_weight={pw_np[i]:.2f}")
    if cfg["imbalance"] == "posweight":
        log(f"pos_weight tensor (applied) = {[round(float(x),2) for x in pw_np]}")
    else:
        log("balanced sampler in use; pos_weight=None (vanilla masked BCE)")
    log("=" * 60)

    t0 = time.time()
    val_feats, val_labels = cache_val_features(backbone, val_loader, cfg["pool"], device, cfg["amp"])
    val_feats = val_feats.to(device)
    val_labels_np = val_labels.numpy()
    val_labels_dev = val_labels.to(device)
    log(f"cached val_feats={tuple(val_feats.shape)} val_labels={tuple(val_labels.shape)} in {time.time()-t0:.1f}s")

    header = (["epoch", "train_loss", "val_loss"]
              + [f"val_auprc_{t}" for t in targets] + ["val_auprc_mean"]
              + [f"val_auroc_{t}" for t in targets] + ["val_auroc_mean"]
              + ["lr", "epoch_time_sec"])
    csv_logger = EpochCSVLogger(run_dir / "train_log.csv", header)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)

    best_mean_auprc, best_epoch, global_step = -1.0, -1, 0
    triv_str = " | ".join(f"{t}={pos_rate_train[i]:.4f}" for i, t in enumerate(targets))

    for epoch in range(1, cfg["max_epochs"] + 1):
        backbone.eval()
        head.train()
        epoch_t0 = time.time()
        loss_sum, loss_n = 0.0, 0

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
                loss = masked_bce_with_logits(logits, lbls, pos_weight=pos_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * imgs.size(0)
            loss_n += imgs.size(0)
            global_step += 1
        train_loss = loss_sum / max(1, loss_n)

        head.eval()
        with torch.no_grad():
            chunks = [head(val_feats[s:s + cfg["batch_size"]]) for s in range(0, val_feats.size(0), cfg["batch_size"])]
            val_logits = torch.cat(chunks)
            v_loss = float(masked_bce_with_logits(val_logits, val_labels_dev, pos_weight=pos_weight).item())
            val_scores = torch.sigmoid(val_logits).cpu().numpy()

        m = per_target_metrics(val_labels_np, val_scores, targets)
        auprc_mean = mean_ignore_none([m[t]["auprc"] for t in targets])
        auroc_mean = mean_ignore_none([m[t]["auroc"] for t in targets])
        epoch_time = time.time() - epoch_t0

        def fmt(v):
            return f"{v:.3f}" if v is not None else "n/a"
        log(f"[epoch {epoch:02d}/{cfg['max_epochs']}] train_loss={train_loss:.4f} val_loss={v_loss:.4f}")
        log("  AUPRC  " + " | ".join(f"{t}={fmt(m[t]['auprc'])} (triv {pos_rate_train[i]:.3f})"
                                     for i, t in enumerate(targets)))
        log("  AUROC  " + " | ".join(f"{t}={fmt(m[t]['auroc'])}" for t in targets))
        log(f"  mean AUPRC={fmt(auprc_mean)}  mean AUROC={fmt(auroc_mean)}  "
            f"(best mean AUPRC so far: {best_mean_auprc:.3f} @ ep{best_epoch:02d})")
        log(f"  lr={lr_now:.2e}  time={epoch_time:.0f}s")

        row = {"epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_loss": f"{v_loss:.6f}",
               "val_auprc_mean": f"{auprc_mean:.6f}" if auprc_mean is not None else "",
               "val_auroc_mean": f"{auroc_mean:.6f}" if auroc_mean is not None else "",
               "lr": f"{lr_now:.6e}", "epoch_time_sec": f"{epoch_time:.2f}"}
        for t in targets:
            row[f"val_auprc_{t}"] = f"{m[t]['auprc']:.6f}" if m[t]["auprc"] is not None else ""
            row[f"val_auroc_{t}"] = f"{m[t]['auroc']:.6f}" if m[t]["auroc"] is not None else ""
        csv_logger.write(row)

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "val_auprc_mean": auprc_mean, "val_auroc_mean": auroc_mean, "per_target": m}
        torch.save(ckpt, run_dir / "ckpt_final.pth")
        if auprc_mean is not None and auprc_mean > best_mean_auprc:
            best_mean_auprc, best_epoch = auprc_mean, epoch
            torch.save(ckpt, run_dir / "ckpt_best_meanAUPRC.pth")

        if epoch == 1:
            ratio = cfg.get("firstepoch_auprc_min_ratio", 1.5)
            failures = []
            for i, t in enumerate(targets):
                a = m[t]["auprc"]
                if a is None or a <= ratio * pos_rate_train[i]:
                    failures.append(f"{t} (auprc={fmt(a)} vs {ratio}×triv={ratio*pos_rate_train[i]:.4f})")
            if failures:
                log(f"  *** GATE C WARNING (epoch 1): {len(failures)} target(s) below {ratio}× trivial: "
                    + "; ".join(failures))
                log("  *** continuing the run (warn-and-continue); investigate / consider scancel if widespread.")
            else:
                log(f"  *** GATE C PASS (epoch 1): all targets exceed {ratio}× trivial AUPRC.")

    log(f"done. final_epoch={cfg['max_epochs']}  best_mean_auprc={best_mean_auprc:.4f} @ ep{best_epoch:02d}")
    log(f"trivial baselines (train pos-rate): {triv_str}")
    stdout_log.close()


if __name__ == "__main__":
    main()
