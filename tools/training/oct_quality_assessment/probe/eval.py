from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import OCTQualityDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci, sweep_f1_threshold


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path: str, backbone, head, pool: str, img_size: int, device,
              batch_size: int, num_workers: int, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    ds = OCTQualityDataset(csv_path, transform=build_eval_transform(img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=True, drop_last=False)
    backbone.eval()
    head.eval()
    all_logits, all_labels = [], []
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
            feats = pool_features(cls, mp, pool).float()
            logits = head(feats)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(lbls.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"]).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  val_auprc={ckpt['val_auprc']:.4f}")

    t0 = time.time()
    val_logits, val_labels = score_csv(cfg["val_csv"], backbone, head, cfg["pool"],
                                       cfg["img_size"], device, cfg["batch_size"],
                                       cfg["num_workers"], cfg["amp"])
    val_probs = 1 / (1 + np.exp(-val_logits))
    best_thr, best_val_f1 = sweep_f1_threshold(val_labels, val_probs)
    print(f"val: thr*={best_thr:.2f}  val_F1*={best_val_f1:.4f}  scored in {time.time()-t0:.1f}s")

    t0 = time.time()
    test_logits, test_labels = score_csv(cfg["test_csv"], backbone, head, cfg["pool"],
                                         cfg["img_size"], device, cfg["batch_size"],
                                         cfg["num_workers"], cfg["amp"])
    test_probs = 1 / (1 + np.exp(-test_logits))
    test_pred = (test_probs >= best_thr).astype(np.int32)
    auroc = float(roc_auc_score(test_labels, test_probs))
    auprc = float(average_precision_score(test_labels, test_probs))
    f1 = float(f1_score(test_labels, test_pred, zero_division=0))
    print(f"test: AUROC={auroc:.4f}  AUPRC={auprc:.4f}  F1={f1:.4f}  scored in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(cfg["seed"])
    n = len(test_labels)
    auroc_ci = bootstrap_ci(lambda idx: roc_auc_score(test_labels[idx], test_probs[idx]),
                            n, rng, n_resamples=args.n_bootstrap)
    auprc_ci = bootstrap_ci(lambda idx: average_precision_score(test_labels[idx], test_probs[idx]),
                            n, rng, n_resamples=args.n_bootstrap)
    f1_ci = bootstrap_ci(lambda idx: f1_score(test_labels[idx], test_pred[idx], zero_division=0),
                         n, rng, n_resamples=args.n_bootstrap)
    print(f"AUROC CI95=[{auroc_ci[0]:.4f}, {auroc_ci[1]:.4f}]")
    print(f"AUPRC CI95=[{auprc_ci[0]:.4f}, {auprc_ci[1]:.4f}]")
    print(f"   F1 CI95=[{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]")

    out_path = run_dir / "test_results.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap", "threshold"])
        w.writerow(["AUROC", f"{auroc:.6f}", f"{auroc_ci[0]:.6f}", f"{auroc_ci[1]:.6f}", args.n_bootstrap, ""])
        w.writerow(["AUPRC", f"{auprc:.6f}", f"{auprc_ci[0]:.6f}", f"{auprc_ci[1]:.6f}", args.n_bootstrap, ""])
        w.writerow(["F1",    f"{f1:.6f}",    f"{f1_ci[0]:.6f}",    f"{f1_ci[1]:.6f}",    args.n_bootstrap, f"{best_thr:.4f}"])
    print(f"wrote {out_path}")

    test_df = OCTQualityDataset(cfg["test_csv"]).df
    assert len(test_df) == n, f"row mismatch: csv={len(test_df)} scored={n}"
    pred_path = run_dir / "predictions.csv"
    with open(pred_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eid", "filepath", "label", "prob"])
        for eid, fp, lab, prob in zip(test_df["eid"], test_df["filepath"],
                                      test_labels.astype(int), test_probs):
            w.writerow([int(eid), fp, int(lab), f"{prob:.6f}"])
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
