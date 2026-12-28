from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CFPDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci, sensitivity_at_specificity, sweep_f1_threshold


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path: str, label_column: str, path_column: str, backbone, head, pool: str,
              img_size: int, device, batch_size: int, num_workers: int,
              amp: bool) -> tuple[np.ndarray, np.ndarray]:
    ds = CFPDataset(csv_path, label_column, path_column, transform=build_eval_transform(img_size))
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


def specificity_score(y_true, y_pred) -> float:
    return float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    label_column = cfg["label_column"]
    path_column = cfg["path_column"]
    source_column = cfg["source_column"]

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"]).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  val_auprc={ckpt['val_auprc']:.4f}")

    t0 = time.time()
    val_logits, val_labels = score_csv(cfg["val_csv"], label_column, path_column, backbone, head,
                                       cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                       cfg["num_workers"], cfg["amp"])
    val_probs = 1 / (1 + np.exp(-val_logits))
    best_thr, best_val_f1 = sweep_f1_threshold(val_labels, val_probs)
    print(f"val: thr*={best_thr:.4f}  val_F1*={best_val_f1:.4f}  scored in {time.time()-t0:.1f}s")

    t0 = time.time()
    test_logits, test_labels = score_csv(cfg["test_csv"], label_column, path_column, backbone, head,
                                         cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                         cfg["num_workers"], cfg["amp"])
    test_probs = 1 / (1 + np.exp(-test_logits))
    test_pred = (test_probs >= best_thr).astype(np.int32)
    print(f"test: scored {len(test_labels)} rows in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(cfg["seed"])
    n = len(test_labels)
    nb = args.n_bootstrap

    auroc = float(roc_auc_score(test_labels, test_probs))
    auprc = float(average_precision_score(test_labels, test_probs))
    trivial_auprc = float(test_labels.mean())
    auroc_ci = bootstrap_ci(lambda i: roc_auc_score(test_labels[i], test_probs[i]), n, rng, nb)
    auprc_ci = bootstrap_ci(lambda i: average_precision_score(test_labels[i], test_probs[i]), n, rng, nb)
    print(f"test: AUROC={auroc:.4f} CI=[{auroc_ci[0]:.4f},{auroc_ci[1]:.4f}]  "
          f"AUPRC={auprc:.4f} CI=[{auprc_ci[0]:.4f},{auprc_ci[1]:.4f}]  "
          f"trivial_AUPRC={trivial_auprc:.4f}")

    f1 = float(f1_score(test_labels, test_pred, zero_division=0))
    precision = float(precision_score(test_labels, test_pred, zero_division=0))
    recall = float(recall_score(test_labels, test_pred, zero_division=0))
    specificity = specificity_score(test_labels, test_pred)
    f1_ci = bootstrap_ci(lambda i: f1_score(test_labels[i], test_pred[i], zero_division=0), n, rng, nb)
    prec_ci = bootstrap_ci(lambda i: precision_score(test_labels[i], test_pred[i], zero_division=0), n, rng, nb)
    rec_ci = bootstrap_ci(lambda i: recall_score(test_labels[i], test_pred[i], zero_division=0), n, rng, nb)
    spec_ci = bootstrap_ci(lambda i: specificity_score(test_labels[i], test_pred[i]), n, rng, nb)
    print(f"test @ thr={best_thr:.4f}: F1={f1:.4f} P={precision:.4f} "
          f"R(sens)={recall:.4f} Spec={specificity:.4f}")

    tn, fp, fn, tp = confusion_matrix(test_labels, test_pred, labels=[0, 1]).ravel()
    print(f"confusion @ thr={best_thr:.4f}: TN={tn} FP={fp} FN={fn} TP={tp}")

    spec_targets = cfg.get("sensitivity_at_specificity_targets", [0.90, 0.95, 0.99])
    sens_rows = []
    for target in spec_targets:
        thr_s, ach_spec, ach_sens = sensitivity_at_specificity(test_labels, test_probs, target)

        def sens_at(i, _thr=thr_s):
            pred = (test_probs[i] >= _thr).astype(np.int32)
            return recall_score(test_labels[i], pred, zero_division=0)

        sens_ci = bootstrap_ci(sens_at, n, rng, nb)
        sens_rows.append((target, thr_s, ach_spec, ach_sens, sens_ci))
        print(f"sens@spec>={target:.2f}: thr={thr_s:.4f} achieved_spec={ach_spec:.4f} "
              f"sens={ach_sens:.4f} CI=[{sens_ci[0]:.4f},{sens_ci[1]:.4f}]")

    test_df = pd.read_csv(cfg["test_csv"])
    if len(test_df) != len(test_labels):
        raise SystemExit("predictions/labels length mismatch with test CSV")
    if not np.array_equal(test_df[label_column].to_numpy(), test_labels.astype(int)):
        raise SystemExit("row order mismatch: scored labels != test CSV labels")
    sources = test_df[source_column].to_numpy()
    source_names = sorted(test_df[source_column].unique())

    per_source = []
    for src in source_names:
        mask = sources == src
        n_src = int(mask.sum())
        y, p, pred = test_labels[mask], test_probs[mask], test_pred[mask]
        s_auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        s_auprc = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        s_triv = float(y.mean())
        s_recall = float(recall_score(y, pred, zero_division=0))
        s_spec = specificity_score(y, pred)
        per_source.append((src, n_src, s_auroc, s_auprc, s_triv, s_recall, s_spec))
        print(f"  [{src}] n={n_src} AUROC={s_auroc:.4f} AUPRC={s_auprc:.4f} "
              f"trivial={s_triv:.4f} recall={s_recall:.4f} spec={s_spec:.4f}")

    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap",
                    "threshold", "target_specificity", "source", "n"])
        w.writerow(["auroc", f"{auroc:.6f}", f"{auroc_ci[0]:.6f}", f"{auroc_ci[1]:.6f}", nb, "", "", "", ""])
        w.writerow(["auprc", f"{auprc:.6f}", f"{auprc_ci[0]:.6f}", f"{auprc_ci[1]:.6f}", nb, "", "", "", ""])
        w.writerow(["trivial_auprc", f"{trivial_auprc:.6f}", "", "", "", "", "", "", ""])
        w.writerow(["f1", f"{f1:.6f}", f"{f1_ci[0]:.6f}", f"{f1_ci[1]:.6f}", nb, f"{best_thr:.4f}", "", "", ""])
        w.writerow(["precision", f"{precision:.6f}", f"{prec_ci[0]:.6f}", f"{prec_ci[1]:.6f}", nb, f"{best_thr:.4f}", "", "", ""])
        w.writerow(["recall", f"{recall:.6f}", f"{rec_ci[0]:.6f}", f"{rec_ci[1]:.6f}", nb, f"{best_thr:.4f}", "", "", ""])
        w.writerow(["specificity", f"{specificity:.6f}", f"{spec_ci[0]:.6f}", f"{spec_ci[1]:.6f}", nb, f"{best_thr:.4f}", "", "", ""])
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            w.writerow([f"sensitivity_at_spec_{target:.2f}", f"{ach_sens:.6f}",
                        f"{sens_ci[0]:.6f}", f"{sens_ci[1]:.6f}", nb, f"{thr_s:.4f}", f"{target:.2f}", "", ""])
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            w.writerow([f"achieved_specificity_at_spec_{target:.2f}", f"{ach_spec:.6f}",
                        "", "", "", f"{thr_s:.4f}", f"{target:.2f}", "", ""])
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            w.writerow([f"threshold_at_spec_{target:.2f}", f"{thr_s:.6f}",
                        "", "", "", f"{thr_s:.4f}", f"{target:.2f}", "", ""])
        for src, n_src, s_auroc, s_auprc, s_triv, s_recall, s_spec in per_source:
            w.writerow(["auroc", f"{s_auroc:.6f}", "", "", "", "", "", src, n_src])
            w.writerow(["auprc", f"{s_auprc:.6f}", "", "", "", "", "", src, n_src])
            w.writerow(["trivial_auprc", f"{s_triv:.6f}", "", "", "", "", "", src, n_src])
            w.writerow(["recall", f"{s_recall:.6f}", "", "", "", f"{best_thr:.4f}", "", src, n_src])
            w.writerow(["specificity", f"{s_spec:.6f}", "", "", "", f"{best_thr:.4f}", "", src, n_src])
    print(f"wrote {res_path}")

    cm_path = run_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        f.write(f"# combined confusion matrix at val-tuned F1 threshold = {best_thr:.4f}\n")
        w = csv.writer(f)
        w.writerow(["", "pred_neg", "pred_pos"])
        w.writerow(["actual_neg", tn, fp])
        w.writerow(["actual_pos", fn, tp])
    print(f"wrote {cm_path}")

    pred_path = run_dir / "predictions.csv"
    pd.DataFrame({
        "source_dataset": test_df[source_column],
        "eid": test_df["eid"].astype(str),
        "image_path": test_df[path_column],
        "label": test_labels.astype(int),
        "prob": test_probs,
    }).to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
