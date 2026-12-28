from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from pycox.models.loss import cox_ph_loss
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CoxDataset, build_eval_transform, build_train_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import (EpochCSVLogger, concordance, make_run_name, set_seed,
                         snapshot_config)

TASK_TAG = "AREDS Cox progression (time-to-event survival)"
FIRST_EPOCH_CINDEX_GATE = 0.60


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
                       device: torch.device, amp: bool):
    backbone.eval()
    feats, events, durations = [], [], []
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, evs, durs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
        f = pool_features(cls, mp, pool).float().cpu()
        feats.append(f)
        events.append(evs)
        durations.append(durs)
    return torch.cat(feats), torch.cat(events), torch.cat(durations)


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

    csv_logger = EpochCSVLogger(run_dir / "train_log.csv")
    stdout_log_path = log_root / f"{run_name}.log"
    stdout_log = open(stdout_log_path, "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        stdout_log.write(line + "\n")

    log(f"TASK: {TASK_TAG} — log-hazard output, Cox partial likelihood")
    log(f"run_name={run_name}")
    log(f"config={args.config}")

    event_column = cfg["event_column"]
    duration_column = cfg["duration_column"]
    path_column = cfg["path_column"]
    device = torch.device("cuda:0")
    log(f"device={device}, cuda_count={torch.cuda.device_count()}, gpu={torch.cuda.get_device_name(0)}")

    train_subset = cfg.get("train_subset_n") or None
    val_subset = cfg.get("val_subset_n") or None

    train_ds = CoxDataset(cfg["train_csv"], event_column, duration_column, path_column,
                          transform=build_train_transform(cfg["img_size"]), subset_n=train_subset)
    val_ds = CoxDataset(cfg["val_csv"], event_column, duration_column, path_column,
                        transform=build_eval_transform(cfg["img_size"]), subset_n=val_subset)
    log(f"train_n={len(train_ds)} val_n={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False,
                            persistent_workers=cfg["num_workers"] > 0)

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"]).to(device)
    log(f"head_in_dim={head_in_dim(cfg['pool'])}  pool={cfg['pool']}")

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    log("caching val features ...")
    t0 = time.time()
    val_feats, val_events, val_durations = cache_val_features(backbone, val_loader, cfg["pool"], device, cfg["amp"])
    log(f"val_feats={tuple(val_feats.shape)} cached in {time.time()-t0:.1f}s "
        f"(val events={int(val_events.sum())}/{len(val_events)})")
    val_feats = val_feats.to(device)
    val_events_np = val_events.numpy()
    val_durations_np = val_durations.numpy()

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = steps_per_epoch * cfg["warmup_epochs"]

    best_cindex = -1.0
    best_epoch = -1
    epochs_no_improve = 0
    global_step = 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        backbone.eval()
        head.train()
        epoch_t0 = time.time()
        loss_sum, loss_n, skipped = 0.0, 0, 0

        bb_autocast = torch.cuda.amp.autocast(dtype=torch.float16) if cfg["amp"] else torch.cuda.amp.autocast(enabled=False)
        for imgs, evs, durs in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            evs = evs.to(device, non_blocking=True)
            durs = durs.to(device, non_blocking=True)

            if evs.sum() == 0:
                skipped += 1
                continue

            lr_now = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg["lr"])
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), bb_autocast:
                cls, mp = backbone.forward_dual(imgs)
            feats = pool_features(cls, mp, cfg["pool"]).float()
            log_h = head(feats)
            loss = cox_ph_loss(log_h, durs, evs)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item()) * imgs.size(0)
            loss_n += imgs.size(0)
            global_step += 1

        train_loss = loss_sum / max(1, loss_n)

        head.eval()
        with torch.no_grad():
            chunks = []
            for start in range(0, val_feats.size(0), cfg["batch_size"]):
                chunks.append(head(val_feats[start:start + cfg["batch_size"]]))
            val_log_h = torch.cat(chunks).float().cpu().numpy()
        val_cindex = concordance(val_durations_np, val_log_h, val_events_np)

        epoch_time = time.time() - epoch_t0
        log(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_cindex={val_cindex:.4f} "
            f"lr={lr_now:.2e} time={epoch_time:.0f}s"
            + (f" (skipped {skipped} zero-event batches)" if skipped else ""))
        log(f"  task: {TASK_TAG} (NOT diagnosis, NOT binary prognosis)")

        csv_logger.write({
            "epoch": epoch, "train_loss": f"{train_loss:.6f}",
            "val_cindex": f"{val_cindex:.6f}", "lr": f"{lr_now:.6e}",
            "epoch_time_sec": f"{epoch_time:.2f}",
        })

        ckpt = {"epoch": epoch, "head_state": head.state_dict(), "config": cfg,
                "val_cindex": val_cindex}
        torch.save(ckpt, run_dir / "last.pt")
        improved = val_cindex > best_cindex + cfg["min_delta"]
        if improved:
            best_cindex = val_cindex
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt, run_dir / "best.pt")
        else:
            epochs_no_improve += 1
        log(f"  [best so far: val_cindex={best_cindex:.4f}  (chance: 0.50)]")

        if epoch == 1 and val_cindex < FIRST_EPOCH_CINDEX_GATE:
            log(f"  WARNING: epoch-1 val_cindex={val_cindex:.4f} < {FIRST_EPOCH_CINDEX_GATE:.2f} sanity floor. "
                f"Run continues; review weights/labels/delta/normalization.")

        if epochs_no_improve >= cfg["patience"]:
            log(f"early stop at epoch={epoch} (best epoch={best_epoch}, best_cindex={best_cindex:.4f})")
            break

    log(f"done. best_epoch={best_epoch} best_cindex={best_cindex:.4f}")
    stdout_log.close()


if __name__ == "__main__":
    main()
