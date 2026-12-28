from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import OCTAgeDataset, build_eval_transform, build_train_transform, compute_age_stats
from probe.model import CLS_PATCH_DIM, MLPHead, build_backbone, pool_cls_patch
from probe.utils import EpochCSVLogger, make_run_name, regression_metrics, set_seed, snapshot_config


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
def cache_val_features(backbone: torch.nn.Module, loader: DataLoader,
                       device: torch.device, amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
    backbone.eval()
    feats, ages = [], []
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, age in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
        feats.append(pool_cls_patch(cls, mp).float().cpu())
        ages.append(age)
    return torch.cat(feats), torch.cat(ages)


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

    csv_logger = EpochCSVLogger(run_dir / "train_log.csv")
    stdout_log = open(log_root / f"{run_name}.log", "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    log(f"run_name={run_name}")
    log(f"config={args.config}")

    device = torch.device("cuda:0")
    log(f"device={device}, cuda_count={torch.cuda.device_count()}, gpu={torch.cuda.get_device_name(0)}")

    age_mean, age_std = compute_age_stats(cfg["train_csv"])
    cfg["age_mean"] = age_mean
    cfg["age_std"] = age_std
    cfg["_run_name"] = run_name
    snapshot_config(cfg, run_dir)
    log(f"age_mean={age_mean:.6f}  age_std={age_std:.6f}  (years, train-only)")

    train_subset = cfg.get("train_subset_n") or None
    val_subset = cfg.get("val_subset_n") or None

    train_ds = OCTAgeDataset(cfg["train_csv"], transform=build_train_transform(cfg["img_size"]),
                             subset_n=train_subset)
    val_ds = OCTAgeDataset(cfg["val_csv"], transform=build_eval_transform(cfg["img_size"]),
                           subset_n=val_subset)
    log(f"train_n={len(train_ds)} val_n={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False,
                            persistent_workers=cfg["num_workers"] > 0)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(CLS_PATCH_DIM, hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.L1Loss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"])

    log("caching val features ...")
    t0 = time.time()
    val_feats, val_ages = cache_val_features(backbone, val_loader, device, cfg["amp"])
    log(f"val_feats={tuple(val_feats.shape)} cached in {time.time()-t0:.1f}s")
    val_feats = val_feats.to(device)
    val_ages_np = val_ages.numpy()
    val_targets_norm = torch.from_numpy((val_ages_np - age_mean) / age_std).to(device)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]

    best_val_mae = float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    global_step = 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        backbone.eval()
        head.train()
        epoch_t0 = time.time()
        loss_sum, loss_n = 0.0, 0

        autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)
        for imgs, age in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            target = ((age.to(device, non_blocking=True) - age_mean) / age_std)

            lr_now = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg["lr"])
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                with torch.no_grad():
                    cls, mp = backbone.forward_dual(imgs)
                feats = pool_cls_patch(cls, mp).float()
                pred = head(feats)
                loss = loss_fn(pred, target)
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
            val_pred_norm = torch.cat(chunks)
            v_loss = loss_fn(val_pred_norm, val_targets_norm).item()
            val_pred_years = (val_pred_norm.cpu().numpy() * age_std) + age_mean

        m = regression_metrics(val_ages_np, val_pred_years)
        epoch_time = time.time() - epoch_t0
        log(f"epoch={epoch:02d}  train_loss={train_loss:.4f}  val_loss={v_loss:.4f}  "
            f"val_mae={m['mae']:.4f}  val_rmse={m['rmse']:.4f}  val_r={m['pearson_r']:.4f}  "
            f"lr={lr_now:.2e}  time={epoch_time:.1f}s")
        csv_logger.write({
            "epoch": epoch, "train_loss": f"{train_loss:.6f}", "val_loss": f"{v_loss:.6f}",
            "val_mae": f"{m['mae']:.6f}", "val_rmse": f"{m['rmse']:.6f}",
            "val_pearson_r": f"{m['pearson_r']:.6f}",
            "lr": f"{lr_now:.6e}", "epoch_time_sec": f"{epoch_time:.2f}",
        })

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "val_mae": m["mae"], "val_rmse": m["rmse"], "val_pearson_r": m["pearson_r"]}
        torch.save(ckpt, run_dir / "last.pt")
        improved = m["mae"] < best_val_mae - cfg["min_delta"]
        if improved:
            best_val_mae = m["mae"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt, run_dir / "best.pt")
            log(f"  ↑ new best val_mae={best_val_mae:.3f} years (saved best.pt)")
        else:
            epochs_no_improve += 1
            log(f"  no improvement ({epochs_no_improve}/{cfg['patience']})  "
                f"[running best val_mae={best_val_mae:.3f} yr | trivial baseline ≈ 6.5 yr]")
            if epochs_no_improve >= cfg["patience"]:
                log(f"early stop at epoch={epoch} (best epoch={best_epoch}, "
                    f"best_val_mae={best_val_mae:.3f} years)")
                break

    log(f"done. best_epoch={best_epoch} best_val_mae={best_val_mae:.3f} years")
    stdout_log.close()


if __name__ == "__main__":
    main()
