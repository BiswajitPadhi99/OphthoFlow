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
from probe.dataset import (BINARY_COLUMNS, RetinaSLODataset, build_eval_transform,
                           build_train_transform, compute_glaucoma_class_weights,
                           compute_pos_weight_binary, glaucoma_class_counts,
                           positive_rate_binary)
from probe.loss import mixed_loss
from probe.model import (GLAUCOMA_SLICE, N_BINARY, N_GLAUCOMA_CLASSES, MLPHead,
                         build_backbone, head_in_dim, pool_features)
from probe.utils import (EpochCSVLogger, glaucoma_metrics, make_run_name, mean_ignore_none,
                         per_label_binary_metrics, set_seed, snapshot_config)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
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


def val_metrics_from_logits(val_logits: torch.Tensor, val_labels_np: np.ndarray):
    bin_logits = val_logits[:, :N_BINARY]
    glaucoma_logits = val_logits[:, GLAUCOMA_SLICE]
    bin_scores = torch.sigmoid(bin_logits).cpu().numpy()
    bin_m = per_label_binary_metrics(val_labels_np[:, :N_BINARY], bin_scores, BINARY_COLUMNS)

    glaucoma_true_all = val_labels_np[:, N_BINARY]
    gmask = ~np.isnan(glaucoma_true_all)
    g_probs = torch.softmax(glaucoma_logits, dim=-1).cpu().numpy()[gmask]
    g_true = glaucoma_true_all[gmask].astype(int)
    g_pred = g_probs.argmax(axis=1)
    g_m = glaucoma_metrics(g_true, g_pred, g_probs, N_GLAUCOMA_CLASSES)
    return bin_m, g_m


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["seed"])
    gen = torch.Generator()
    gen.manual_seed(cfg["seed"])

    run_name = make_run_name(cfg["pool"], cfg["run_tag"])
    out_root = Path(cfg["output_root"])
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["_run_name"] = run_name
    snapshot_config(cfg, run_dir)

    stdout_log = open(run_dir / "stdout.log", "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    device = torch.device("cuda:0")

    train_subset = cfg.get("train_subset_n") or None
    val_subset = cfg.get("val_subset_n") or None
    train_ds = RetinaSLODataset(cfg["train_csv"], cfg["path_column"],
                                transform=build_train_transform(cfg["img_size"]), subset_n=train_subset)
    val_ds = RetinaSLODataset(cfg["val_csv"], cfg["path_column"],
                              transform=build_eval_transform(cfg["img_size"]), subset_n=val_subset)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=gen,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False,
                            persistent_workers=cfg["num_workers"] > 0)

    pos_rate = positive_rate_binary(cfg["train_csv"])
    bin_pw_np = compute_pos_weight_binary(cfg["train_csv"])
    glaucoma_cw_np = compute_glaucoma_class_weights(cfg["train_csv"], N_GLAUCOMA_CLASSES)
    glaucoma_counts = glaucoma_class_counts(cfg["train_csv"], N_GLAUCOMA_CLASSES)
    bin_pos_weight = torch.tensor(bin_pw_np, dtype=torch.float32, device=device)
    glaucoma_class_weight = torch.tensor(glaucoma_cw_np, dtype=torch.float32, device=device)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"], img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])

    n_frozen = sum(p.numel() for p in backbone.parameters() if not p.requires_grad)
    n_grad_bb = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    n_head = sum(p.numel() for p in head.parameters())
    free_b, total_b = torch.cuda.mem_get_info(device)
    log("=" * 64)
    log(f"run_name={run_name}  seed={cfg['seed']}  config={args.config}")
    log(f"device={torch.cuda.get_device_name(0)}  VRAM free={free_b/1e9:.1f}/{total_b/1e9:.1f} GB")
    log(f"train_n={len(train_ds)} val_n={len(val_ds)} pool={cfg['pool']} "
        f"head_in_dim={head_in_dim(cfg['pool'])} n_logits=6 (3 binary + 3 glaucoma)")
    log(f"backbone frozen params={n_frozen:,} (trainable in backbone={n_grad_bb})  head params={n_head:,}")
    assert n_grad_bb == 0, "backbone is not fully frozen!"
    for i, c in enumerate(BINARY_COLUMNS):
        log(f"  binary {c}: train pos_rate(trivial AUPRC)={pos_rate[i]:.4f}  pos_weight={bin_pw_np[i]:.3f}")
    log(f"  glaucoma 3-class counts (train, non-NaN) = {glaucoma_counts.tolist()}  "
        f"inv-freq weights = {[round(float(x),4) for x in glaucoma_cw_np]}")
    log("=" * 64)

    t0 = time.time()
    val_feats, val_labels = cache_val_features(backbone, val_loader, cfg["pool"], device, cfg["amp"])
    val_feats = val_feats.to(device)
    val_labels_np = val_labels.numpy()
    val_labels_dev = val_labels.to(device)
    log(f"cached val_feats={tuple(val_feats.shape)} val_labels={tuple(val_labels.shape)} in {time.time()-t0:.1f}s")

    header = (["epoch", "train_loss", "val_loss"]
              + [f"val_auprc_{c}" for c in BINARY_COLUMNS] + ["val_auprc_bin_mean"]
              + [f"val_auroc_{c}" for c in BINARY_COLUMNS]
              + ["val_glaucoma_qwk", "val_glaucoma_macrof1", "val_glaucoma_acc", "val_glaucoma_macroauroc"]
              + ["val_selection_score", "lr", "epoch_time_sec"])
    csv_logger = EpochCSVLogger(run_dir / "train_log.csv", header)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)

    best_score, best_epoch, global_step = -1.0, -1, 0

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
                loss = mixed_loss(logits, lbls, bin_pos_weight=bin_pos_weight,
                                  glaucoma_class_weight=glaucoma_class_weight)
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
            v_loss = float(mixed_loss(val_logits, val_labels_dev, bin_pos_weight=bin_pos_weight,
                                      glaucoma_class_weight=glaucoma_class_weight).item())
        bin_m, g_m = val_metrics_from_logits(val_logits, val_labels_np)

        auprc_bin_mean = mean_ignore_none([bin_m[c]["auprc"] for c in BINARY_COLUMNS])
        g_auroc = g_m["macro_auroc_ovr"]
        selection_score = mean_ignore_none([auprc_bin_mean, g_auroc])
        epoch_time = time.time() - epoch_t0

        def fmt(v):
            return f"{v:.3f}" if v is not None else "n/a"
        log(f"[epoch {epoch:02d}/{cfg['max_epochs']}] train_loss={train_loss:.4f} val_loss={v_loss:.4f}")
        log("  binary AUPRC  " + " | ".join(f"{c}={fmt(bin_m[c]['auprc'])} (triv {pos_rate[i]:.3f})"
                                            for i, c in enumerate(BINARY_COLUMNS)))
        log("  binary AUROC  " + " | ".join(f"{c}={fmt(bin_m[c]['auroc'])}" for c in BINARY_COLUMNS))
        log(f"  glaucoma  qwk={fmt(g_m['qwk'])} macroF1={fmt(g_m['macro_f1'])} "
            f"acc={fmt(g_m['accuracy'])} macroAUROC={fmt(g_auroc)}")
        log(f"  selection_score={fmt(selection_score)}  (best {best_score:.3f} @ ep{best_epoch:02d})  "
            f"lr={lr_now:.2e}  time={epoch_time:.0f}s")

        row = {"epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_loss": f"{v_loss:.6f}",
               "val_auprc_bin_mean": f"{auprc_bin_mean:.6f}" if auprc_bin_mean is not None else "",
               "val_glaucoma_qwk": f"{g_m['qwk']:.6f}", "val_glaucoma_macrof1": f"{g_m['macro_f1']:.6f}",
               "val_glaucoma_acc": f"{g_m['accuracy']:.6f}",
               "val_glaucoma_macroauroc": f"{g_auroc:.6f}" if g_auroc is not None else "",
               "val_selection_score": f"{selection_score:.6f}" if selection_score is not None else "",
               "lr": f"{lr_now:.6e}", "epoch_time_sec": f"{epoch_time:.2f}"}
        for i, c in enumerate(BINARY_COLUMNS):
            row[f"val_auprc_{c}"] = f"{bin_m[c]['auprc']:.6f}" if bin_m[c]["auprc"] is not None else ""
            row[f"val_auroc_{c}"] = f"{bin_m[c]['auroc']:.6f}" if bin_m[c]["auroc"] is not None else ""
        csv_logger.write(row)

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "selection_score": selection_score, "binary": bin_m, "glaucoma": g_m}
        torch.save(ckpt, run_dir / "last.pt")
        if selection_score is not None and selection_score > best_score:
            best_score, best_epoch = selection_score, epoch
            torch.save(ckpt, run_dir / "best.pt")

        if epoch == 1:
            ratio = cfg.get("firstepoch_auprc_min_ratio", 1.5)
            failures = []
            for i, c in enumerate(BINARY_COLUMNS):
                a = bin_m[c]["auprc"]
                if a is None or a <= ratio * pos_rate[i]:
                    failures.append(f"{c} (auprc={fmt(a)} vs {ratio}x triv={ratio*pos_rate[i]:.4f})")
            if g_auroc is None or g_auroc <= 0.55:
                failures.append(f"glaucoma macroAUROC={fmt(g_auroc)} (<=0.55)")
            if failures:
                log(f"  *** FIRST-EPOCH WARNING: {len(failures)} sanity check(s) low: " + "; ".join(failures))
                log("  *** continuing the run (warn-and-continue); investigate if it stays low.")
            else:
                log("  *** FIRST-EPOCH SANITY PASS: binary AUPRCs exceed 1.5x trivial; glaucoma AUROC > 0.55.")

    log(f"done. final_epoch={cfg['max_epochs']}  best_selection_score={best_score:.4f} @ ep{best_epoch:02d}")
    triv_str = " | ".join(f"{c}={pos_rate[i]:.4f}" for i, c in enumerate(BINARY_COLUMNS))
    log(f"binary trivial baselines (train pos-rate): {triv_str}")
    stdout_log.close()


if __name__ == "__main__":
    main()
