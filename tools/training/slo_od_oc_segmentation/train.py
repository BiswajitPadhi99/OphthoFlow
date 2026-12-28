import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from segmentation_models_pytorch.losses import DiceLoss

import paths
from inference._common import load_model
import dataset as ds_mod
import metrics as M


def build_model(device):
    model = load_model(paths.PUBLIC_CKPT, paths.OUTPUT_CHANNELS, device=device)
    return model


def report_head_alignment(model):
    raw = torch.load(paths.PUBLIC_CKPT, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    ckpt_keys = {k.replace("module.", "").replace("model.", "") for k in sd}
    head_params = [n for n, _ in model.named_parameters() if n.startswith("decoder_modules.1.")]
    matched = [n for n in head_params if n in ckpt_keys]
    print(f"[GATE1] od_oc head params={len(head_params)} matched_in_ckpt={len(matched)}")
    assert head_params and len(matched) == len(head_params), \
        "od_oc head did NOT fully load from checkpoint — alignment broken, STOP."


def set_trainable(model, mode):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.decoder_modules[paths.HEAD_ODOC].parameters():
        p.requires_grad = True
    if mode == "full":
        for p in model.swinViT.parameters():
            p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    n = sum(p.numel() for p in trainable)
    print(f"[mode={mode}] trainable params={n:,}")
    return trainable


def od_oc_logits(model, x):
    return model(x)[0][paths.HEAD_ODOC]


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    scores = []
    for img, mask in loader:
        logits = od_oc_logits(model, img.to(device))
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        gt = mask.numpy()
        for i in range(pred.shape[0]):
            s = M.od_oc_sample_dice(pred[i], gt[i])
            if not np.isnan(s):
                scores.append(s)
    return float(np.mean(scores)) if scores else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["frozen", "full"], required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--overfit_one_batch", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} args={vars(args)}")

    model = build_model(device)
    report_head_alignment(model)
    trainable = set_trainable(model, args.mode)

    ce = torch.nn.CrossEntropyLoss()
    dice = DiceLoss(mode="multiclass")
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    train_ds = ds_mod.SLOSegDataset(paths.TRAIN_CSV, split="train", augment=True)
    val_ds = ds_mod.SLOSegDataset(paths.VAL_CSV, split="val", augment=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, drop_last=True, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    if args.overfit_one_batch:
        img, mask = next(iter(train_ld))
        img, mask = img.to(device), mask.to(device)
        model.train()
        for step in range(200):
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                logits = od_oc_logits(model, img)
                loss = ce(logits, mask) + 1.5 * dice(logits, mask)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if step % 20 == 0:
                pred = torch.argmax(logits, 1).detach().cpu().numpy()
                d = np.nanmean([M.od_oc_sample_dice(pred[i], mask[i].cpu().numpy())
                                for i in range(pred.shape[0])])
                print(f"  overfit step {step} loss={loss.item():.4f} dice={d:.4f}")
        return

    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for img, mask in train_ld:
            img, mask = img.to(device), mask.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                logits = od_oc_logits(model, img)
                loss = ce(logits, mask) + 1.5 * dice(logits, mask)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            running += loss.item()
        sched.step()
        val_dice = validate(model, val_ld, device)
        print(f"epoch {epoch} train_loss={running/len(train_ld):.4f} val_dice={val_dice:.4f}", flush=True)
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pt"))
        if val_dice > best:
            best = val_dice
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
            print(f"  new best val_dice={best:.4f} -> best.pt", flush=True)
    print(f"DONE best_val_dice={best:.4f}")


if __name__ == "__main__":
    main()
