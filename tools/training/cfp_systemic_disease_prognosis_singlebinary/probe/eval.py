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
from probe.dataset import CFPSingleDiseaseDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci, sensitivity_at_specificity, sweep_f1_threshold


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, disease, path_column, backbone, head, pool, img_size,
              device, batch_size, num_workers, amp):
    ds = CFPSingleDiseaseDataset(csv_path, disease, path_column,
                                 transform=build_eval_transform(img_size))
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
    return np.concatenate(all_logits), np.concatenate(all_labels), ds.df


def specificity_score(y_true, y_pred) -> float:
    return float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))


def _fmt(x) -> str:
    return "" if x is None else f"{x:.6f}"


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    disease = cfg["disease"]
    path_column = cfg["path_column"]

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"]).to(device)
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"[{disease}] loaded best.pt epoch={ckpt['epoch']} val_auprc={ckpt['val_auprc']:.4f}")

    def score(csv_path):
        return score_csv(csv_path, disease, path_column, backbone, head, cfg["pool"],
                         cfg["img_size"], device, cfg["batch_size"], cfg["num_workers"], cfg["amp"])

    t0 = time.time()
    val_logits, val_labels, _ = score(cfg["val_csv"])
    val_probs = 1 / (1 + np.exp(-val_logits))
    best_thr, best_val_f1 = sweep_f1_threshold(val_labels, val_probs)
    print(f"[{disease}] val: thr*={best_thr:.4f} val_F1*={best_val_f1:.4f} ({time.time()-t0:.1f}s)")

    t0 = time.time()
    test_logits, test_labels, test_df = score(cfg["test_csv"])
    test_probs = 1 / (1 + np.exp(-test_logits))
    test_pred = (test_probs >= best_thr).astype(np.int32)
    n = len(test_labels)
    n_pos = int(test_labels.sum())
    n_neg = n - n_pos
    print(f"[{disease}] test: {n} rows (pos={n_pos} neg={n_neg}) in {time.time()-t0:.1f}s")

    has_ci = n_pos >= cfg["bootstrap_min_test_positives"]
    do_sens = disease in cfg.get("sens_at_spec_diseases", [])
    rng = np.random.default_rng(cfg["seed"])
    nb = args.n_bootstrap
    ci = (lambda fn: bootstrap_ci(fn, n, rng, nb)) if has_ci else (lambda fn: (None, None))
    nb_col = nb if has_ci else ""

    auroc = float(roc_auc_score(test_labels, test_probs))
    auprc = float(average_precision_score(test_labels, test_probs))
    trivial_auprc = float(test_labels.mean())
    auroc_ci = ci(lambda i: roc_auc_score(test_labels[i], test_probs[i]))
    auprc_ci = ci(lambda i: average_precision_score(test_labels[i], test_probs[i]))
    print(f"[{disease}] AUROC={auroc:.4f} AUPRC={auprc:.4f} trivial={trivial_auprc:.4f} "
          f"(bootstrap_ci={has_ci})")

    f1 = float(f1_score(test_labels, test_pred, zero_division=0))
    precision = float(precision_score(test_labels, test_pred, zero_division=0))
    recall = float(recall_score(test_labels, test_pred, zero_division=0))
    specificity = specificity_score(test_labels, test_pred)
    f1_ci = ci(lambda i: f1_score(test_labels[i], test_pred[i], zero_division=0))
    prec_ci = ci(lambda i: precision_score(test_labels[i], test_pred[i], zero_division=0))
    rec_ci = ci(lambda i: recall_score(test_labels[i], test_pred[i], zero_division=0))
    spec_ci = ci(lambda i: specificity_score(test_labels[i], test_pred[i]))
    print(f"[{disease}] @thr={best_thr:.4f}: F1={f1:.4f} P={precision:.4f} R={recall:.4f} Spec={specificity:.4f}")

    tn, fp, fn_, tp = confusion_matrix(test_labels, test_pred, labels=[0, 1]).ravel()
    print(f"[{disease}] confusion @thr={best_thr:.4f}: TN={tn} FP={fp} FN={fn_} TP={tp}")

    sens_rows = []
    if do_sens:
        for target in cfg.get("sens_at_spec_targets", [0.90, 0.95, 0.99]):
            thr_s, ach_spec, ach_sens = sensitivity_at_specificity(test_labels, test_probs, target)

            def sens_at(i, _thr=thr_s):
                return recall_score(test_labels[i], (test_probs[i] >= _thr).astype(np.int32), zero_division=0)

            sens_ci = ci(sens_at)
            sens_rows.append((target, thr_s, ach_spec, ach_sens, sens_ci))
            print(f"[{disease}] sens@spec>={target:.2f}: thr={thr_s:.4f} "
                  f"achieved_spec={ach_spec:.4f} sens={ach_sens:.4f}")

    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap",
                    "threshold", "target_specificity", "n_pos", "n_neg"])

        def row(metric, value, ci_pair=(None, None), thr="", spec=""):
            w.writerow([metric, f"{value:.6f}", _fmt(ci_pair[0]), _fmt(ci_pair[1]),
                        nb_col, thr, spec, n_pos, n_neg])

        row("auroc", auroc, auroc_ci)
        row("auprc", auprc, auprc_ci)
        w.writerow(["trivial_auprc", f"{trivial_auprc:.6f}", "", "", "", "", "", n_pos, n_neg])
        row("f1", f1, f1_ci, thr=f"{best_thr:.4f}")
        row("precision", precision, prec_ci, thr=f"{best_thr:.4f}")
        row("recall", recall, rec_ci, thr=f"{best_thr:.4f}")
        row("specificity", specificity, spec_ci, thr=f"{best_thr:.4f}")
        w.writerow(["threshold_val_f1", f"{best_thr:.6f}", "", "", "", f"{best_thr:.4f}", "", n_pos, n_neg])
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            w.writerow([f"sensitivity_at_spec_{target:.2f}", f"{ach_sens:.6f}", _fmt(sens_ci[0]),
                        _fmt(sens_ci[1]), nb_col, f"{thr_s:.4f}", f"{target:.2f}", n_pos, n_neg])
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            w.writerow([f"achieved_specificity_at_spec_{target:.2f}", f"{ach_spec:.6f}",
                        "", "", "", f"{thr_s:.4f}", f"{target:.2f}", n_pos, n_neg])
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            w.writerow([f"threshold_at_spec_{target:.2f}", f"{thr_s:.6f}",
                        "", "", "", f"{thr_s:.4f}", f"{target:.2f}", n_pos, n_neg])
    print(f"[{disease}] wrote {res_path}")

    cm_path = run_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        f.write(f"# confusion matrix at val-tuned F1 threshold = {best_thr:.4f}  (disease={disease})\n")
        w = csv.writer(f)
        w.writerow(["", "pred_neg", "pred_pos"])
        w.writerow(["actual_neg", tn, fp])
        w.writerow(["actual_pos", fn_, tp])
    print(f"[{disease}] wrote {cm_path}")

    if len(test_df) != len(test_labels):
        raise SystemExit("predictions/labels length mismatch with scored test rows")
    if not np.array_equal(test_df[disease].to_numpy().astype(int), test_labels.astype(int)):
        raise SystemExit("row order mismatch: scored labels != filtered test CSV labels")
    pred_path = run_dir / "predictions.csv"
    pd.DataFrame({
        "eid": test_df["eid"],
        "filepath": test_df[path_column],
        "image_date": test_df["image_date"],
        "years_to_data_freeze": test_df["years_to_data_freeze"],
        "label": test_labels.astype(int),
        "prob": test_probs,
    }).to_csv(pred_path, index=False)
    print(f"[{disease}] wrote {pred_path}")


if __name__ == "__main__":
    main()
