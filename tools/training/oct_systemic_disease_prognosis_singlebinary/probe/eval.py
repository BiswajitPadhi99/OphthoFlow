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
from probe.dataset import SingleDiseaseDataset, build_eval_transform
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
    ds = SingleDiseaseDataset(csv_path, disease, path_column, transform=build_eval_transform(img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=True, drop_last=False)
    backbone.eval()
    head.eval()
    all_logits, all_labels = [], []
    autocast_ctx = (torch.cuda.amp.autocast(dtype=torch.float16) if amp
                    else torch.cuda.amp.autocast(enabled=False))
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
            feats = pool_features(cls, mp, pool).float()
            logits = head(feats).squeeze(-1)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(lbls.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels).astype(int), ds.df


def specificity_score(y_true, y_pred) -> float:
    return float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    disease = cfg["disease"]
    path_column = cfg["path_column"]
    pool = cfg["pool"]

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(pool), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"], num_outputs=int(cfg["num_outputs"])).to(device)
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt epoch={ckpt['epoch']} disease={disease} val_auprc={ckpt['val_auprc']:.4f}")

    def score(csv_path):
        return score_csv(csv_path, disease, path_column, backbone, head, pool, cfg["img_size"],
                         device, cfg["batch_size"], cfg["num_workers"], cfg["amp"])

    t0 = time.time()
    val_logits, val_labels, _ = score(cfg["val_csv"])
    val_probs = 1 / (1 + np.exp(-val_logits))
    best_thr, best_val_f1 = sweep_f1_threshold(val_labels, val_probs)
    print(f"val: thr*={best_thr:.4f} val_F1*={best_val_f1:.4f} scored in {time.time()-t0:.1f}s")

    t0 = time.time()
    test_logits, test_labels, test_df = score(cfg["test_csv"])
    test_probs = 1 / (1 + np.exp(-test_logits))
    test_pred = (test_probs >= best_thr).astype(np.int32)
    n = len(test_labels)
    n_pos = int(test_labels.sum())
    print(f"test: scored {n} rows ({n_pos} pos) in {time.time()-t0:.1f}s")

    do_ci = n_pos >= int(cfg["bootstrap_min_test_positives"])
    do_sens = disease in list(cfg.get("sens_at_spec_diseases", []))
    rng = np.random.default_rng(cfg["seed"])
    nb = args.n_bootstrap if do_ci else 0

    def ci(fn):
        return bootstrap_ci(fn, n, rng, args.n_bootstrap) if do_ci else (float("nan"), float("nan"))

    auroc = float(roc_auc_score(test_labels, test_probs))
    auprc = float(average_precision_score(test_labels, test_probs))
    trivial_auprc = float(test_labels.mean())
    auroc_ci = ci(lambda i: roc_auc_score(test_labels[i], test_probs[i]))
    auprc_ci = ci(lambda i: average_precision_score(test_labels[i], test_probs[i]))
    print(f"test: AUROC={auroc:.4f} CI={_fmt(auroc_ci, do_ci)}  "
          f"AUPRC={auprc:.4f} CI={_fmt(auprc_ci, do_ci)}  trivial_AUPRC={trivial_auprc:.4f}"
          f"  (CIs {'on' if do_ci else 'OFF: <100 pos'})")

    f1 = float(f1_score(test_labels, test_pred, zero_division=0))
    precision = float(precision_score(test_labels, test_pred, zero_division=0))
    recall = float(recall_score(test_labels, test_pred, zero_division=0))
    specificity = specificity_score(test_labels, test_pred)
    f1_ci = ci(lambda i: f1_score(test_labels[i], test_pred[i], zero_division=0))
    prec_ci = ci(lambda i: precision_score(test_labels[i], test_pred[i], zero_division=0))
    rec_ci = ci(lambda i: recall_score(test_labels[i], test_pred[i], zero_division=0))
    spec_ci = ci(lambda i: specificity_score(test_labels[i], test_pred[i]))
    print(f"test @ thr={best_thr:.4f}: F1={f1:.4f} P={precision:.4f} R(sens)={recall:.4f} Spec={specificity:.4f}")

    tn, fp, fn, tp = confusion_matrix(test_labels, test_pred, labels=[0, 1]).ravel()
    print(f"confusion @ thr={best_thr:.4f}: TN={tn} FP={fp} FN={fn} TP={tp}")

    sens_rows = []
    if do_sens:
        for target in cfg.get("sens_at_spec_targets", [0.90, 0.95, 0.99]):
            thr_s, ach_spec, ach_sens = sensitivity_at_specificity(test_labels, test_probs, target)

            def sens_at(i, _thr=thr_s):
                return recall_score(test_labels[i], (test_probs[i] >= _thr).astype(np.int32), zero_division=0)

            sens_ci = ci(sens_at)
            sens_rows.append((target, thr_s, ach_spec, ach_sens, sens_ci))
            print(f"sens@spec>={target:.2f}: thr={thr_s:.4f} achieved_spec={ach_spec:.4f} "
                  f"sens={ach_sens:.4f} CI={_fmt(sens_ci, do_ci)}")
    else:
        print(f"sens@spec skipped for disease={disease} (not in sens_at_spec_diseases)")

    def cilo(c): return f"{c[0]:.6f}" if do_ci else ""
    def cihi(c): return f"{c[1]:.6f}" if do_ci else ""
    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "disease", "value", "ci_low", "ci_high", "n_bootstrap",
                    "threshold", "target_specificity", "n_pos", "n_valid"])
        w.writerow(["auroc", disease, f"{auroc:.6f}", cilo(auroc_ci), cihi(auroc_ci), nb, "", "", n_pos, n])
        w.writerow(["auprc", disease, f"{auprc:.6f}", cilo(auprc_ci), cihi(auprc_ci), nb, "", "", n_pos, n])
        w.writerow(["trivial_auprc", disease, f"{trivial_auprc:.6f}", "", "", "", "", "", n_pos, n])
        w.writerow(["f1", disease, f"{f1:.6f}", cilo(f1_ci), cihi(f1_ci), nb, f"{best_thr:.4f}", "", n_pos, n])
        w.writerow(["precision", disease, f"{precision:.6f}", cilo(prec_ci), cihi(prec_ci), nb, f"{best_thr:.4f}", "", n_pos, n])
        w.writerow(["recall", disease, f"{recall:.6f}", cilo(rec_ci), cihi(rec_ci), nb, f"{best_thr:.4f}", "", n_pos, n])
        w.writerow(["specificity", disease, f"{specificity:.6f}", cilo(spec_ci), cihi(spec_ci), nb, f"{best_thr:.4f}", "", n_pos, n])
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            w.writerow([f"sensitivity_at_spec_{target:.2f}", disease, f"{ach_sens:.6f}",
                        cilo(sens_ci), cihi(sens_ci), nb, f"{thr_s:.4f}", f"{target:.2f}", n_pos, n])
            w.writerow([f"achieved_specificity_at_spec_{target:.2f}", disease, f"{ach_spec:.6f}",
                        "", "", "", f"{thr_s:.4f}", f"{target:.2f}", n_pos, n])
    print(f"wrote {res_path}")

    cm_path = run_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        f.write(f"# {disease}: confusion matrix at val-tuned F1 threshold = {best_thr:.4f}\n")
        w = csv.writer(f)
        w.writerow(["", "pred_neg", "pred_pos"])
        w.writerow(["actual_neg", tn, fp])
        w.writerow(["actual_pos", fn, tp])
    print(f"wrote {cm_path}")

    if len(test_df) != n:
        raise SystemExit("predictions/labels length mismatch with scored test rows")
    if not np.array_equal(test_df[disease].to_numpy().astype(int), test_labels):
        raise SystemExit("row order mismatch: scored labels != filtered test CSV labels")
    pred_path = run_dir / "predictions.csv"
    pd.DataFrame({
        "eid": test_df["eid"],
        "filepath": test_df[path_column],
        "image_date": test_df["image_date"],
        "years_to_data_freeze": test_df[cfg["years_column"]],
        "label": test_labels,
        "prob": test_probs,
    }).to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")


def _fmt(c, on):
    return f"[{c[0]:.4f},{c[1]:.4f}]" if on else "n/a"


if __name__ == "__main__":
    main()
