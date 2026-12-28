import argparse
import csv
import os
import shutil
import time

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from dataset import ModalityDataset
from model import build_model
from utils import load_config, set_seed


def make_run_dir(cfg):
    stamp = os.environ.get("RUN_STAMP", "run")
    name = f"{stamp}_resnet_{cfg['run_tag']}"
    d = os.path.join(cfg["output_root"], name)
    os.makedirs(d, exist_ok=True)
    return name, d


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    ys, ps, losses = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        losses.append(criterion(logits, y).item())
        ps.append(logits.argmax(1).cpu())
        ys.append(y.cpu())
    import torch as _t
    y_true = _t.cat(ys).numpy()
    y_pred = _t.cat(ps).numpy()
    return (sum(losses) / len(losses),
            accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_epochs", type=int, default=None, help="override (dry run)")
    ap.add_argument("--subset", type=int, default=None, help="cap rows per split (dry run)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_epochs is not None:
        cfg["max_epochs"] = args.max_epochs
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_name, run_dir = make_run_dir(cfg)
    print(f"[run] {run_dir}")

    train_ds = ModalityDataset(cfg["train_csv"], cfg, train=True)
    val_ds = ModalityDataset(cfg["val_csv"], cfg, train=False)
    if args.subset:
        train_ds.df = train_ds.df.groupby(cfg["label_column"], group_keys=False).head(args.subset // 4)
        val_ds.df = val_ds.df.groupby(cfg["label_column"], group_keys=False).head(max(1, args.subset // 8))

    train_ld = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=cfg["num_workers"], pin_memory=True, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=True)

    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    warmup = max(1, cfg["warmup_epochs"])
    sched = SequentialLR(
        opt,
        [LinearLR(opt, start_factor=0.01, total_iters=warmup),
         CosineAnnealingLR(opt, T_max=max(1, cfg["max_epochs"] - warmup))],
        milestones=[warmup],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])

    log_path = os.path.join(run_dir, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1", "lr", "epoch_time_sec"])
    shutil.copy(args.config, os.path.join(run_dir, "config.yaml"))

    best_f1 = -1.0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        t0 = time.time()
        run_loss, n = 0.0, 0
        for x, y in train_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=cfg["amp"]):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        train_loss = run_loss / n
        val_loss, val_acc, val_f1 = evaluate(model, val_ld, device, criterion)
        dt = time.time() - t0
        lr = opt.param_groups[0]["lr"]

        torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
        tag = ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
            tag = " [best so far]"
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}",
                                    f"{val_acc:.4f}", f"{val_f1:.4f}", f"{lr:.2e}", f"{dt:.1f}"])
        print(f"epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"acc {val_acc:.4f} | macroF1 {val_f1:.4f}{tag} | "
              f"(trivial acc 0.25) | {dt:.0f}s | lr {lr:.2e}", flush=True)
        if epoch == 1 and val_f1 < 0.80:
            print(f"WARNING: epoch-1 val_macro_f1 {val_f1:.4f} < 0.80 floor; continuing.", flush=True)
        if epoch == 1 and dt > 600:
            print(f"WARNING: epoch-1 took {dt:.0f}s > 600s — dataloader likely bottlenecked.", flush=True)

    print(f"[done] best val_macro_f1 = {best_f1:.4f} | run_dir = {run_dir}")
    with open(os.path.join(run_dir, "RUN_NAME"), "w") as f:
        f.write(run_name)


if __name__ == "__main__":
    main()
