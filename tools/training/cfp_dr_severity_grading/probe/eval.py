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
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CFPDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci, sensitivity_at_specificity, sweep_f1_threshold

CLASS_LABELS = ["no_DR", "mild", "moderate", "severe", "proliferative"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    return ap.parse_args()


def _safe(fn):
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except Exception:
            return float("nan")
    return wrapped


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


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    label_column = cfg["label_column"]
    path_column = cfg["path_column"]
    source_column = cfg["source_column"]
    num_classes = int(cfg["num_classes"])
    labels = list(range(num_classes))
    nb = args.n_bootstrap

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"], num_classes=num_classes).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  val_qwk={ckpt['val_qwk']:.4f}")

    t0 = time.time()
    val_logits, val_labels = score_csv(cfg["val_csv"], label_column, path_column, backbone, head,
                                       cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                       cfg["num_workers"], cfg["amp"])
    val_probs = softmax_np(val_logits)
    val_bin_true = (val_labels > 0).astype(np.int32)
    val_bin_prob = 1.0 - val_probs[:, 0]
    bin_thr, bin_val_f1 = sweep_f1_threshold(val_bin_true, val_bin_prob)
    print(f"val: binary-collapse F1 thr*={bin_thr:.4f}  val_F1*={bin_val_f1:.4f}  "
          f"scored in {time.time()-t0:.1f}s")

    t0 = time.time()
    test_logits, test_labels = score_csv(cfg["test_csv"], label_column, path_column, backbone, head,
                                         cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                         cfg["num_workers"], cfg["amp"])
    test_probs = softmax_np(test_logits)
    test_pred = test_logits.argmax(axis=1)
    print(f"test: scored {len(test_labels)} rows in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(cfg["seed"])
    n = len(test_labels)

    qwk = float(cohen_kappa_score(test_labels, test_pred, weights="quadratic", labels=labels))
    macro_f1 = float(f1_score(test_labels, test_pred, average="macro", labels=labels, zero_division=0))
    micro_f1 = float(f1_score(test_labels, test_pred, average="micro", labels=labels, zero_division=0))
    macro_auroc = float(roc_auc_score(test_labels, test_probs, multi_class="ovr",
                                      average="macro", labels=labels))
    qwk_ci = bootstrap_ci(_safe(lambda i: cohen_kappa_score(test_labels[i], test_pred[i],
                          weights="quadratic", labels=labels)), n, rng, nb)
    macro_f1_ci = bootstrap_ci(_safe(lambda i: f1_score(test_labels[i], test_pred[i],
                               average="macro", labels=labels, zero_division=0)), n, rng, nb)
    micro_f1_ci = bootstrap_ci(_safe(lambda i: f1_score(test_labels[i], test_pred[i],
                               average="micro", labels=labels, zero_division=0)), n, rng, nb)
    macro_auroc_ci = bootstrap_ci(_safe(lambda i: roc_auc_score(test_labels[i], test_probs[i],
                                  multi_class="ovr", average="macro", labels=labels)), n, rng, nb)

    majority_class = int(np.bincount(test_labels, minlength=num_classes).argmax())
    trivial_pred = np.full_like(test_labels, majority_class)
    trivial_macro_f1 = float(f1_score(test_labels, trivial_pred, average="macro",
                                      labels=labels, zero_division=0))
    print(f"test 5-class: QWK={qwk:.4f} [{qwk_ci[0]:.4f},{qwk_ci[1]:.4f}]  "
          f"macroF1={macro_f1:.4f}  microF1={micro_f1:.4f}  macroAUROC={macro_auroc:.4f}")
    print(f"  trivial (always class {majority_class}): QWK=0.0  macroF1={trivial_macro_f1:.4f}")

    prec_c = precision_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    rec_c = recall_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    f1_c = f1_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    support_c = np.bincount(test_labels, minlength=num_classes)
    for c in labels:
        print(f"  class {c} ({CLASS_LABELS[c]}): P={prec_c[c]:.3f} R={rec_c[c]:.3f} "
              f"F1={f1_c[c]:.3f} support={support_c[c]}")

    cm = confusion_matrix(test_labels, test_pred, labels=labels)
    cm_rownorm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    test_df = pd.read_csv(cfg["test_csv"])
    if len(test_df) != n:
        raise SystemExit("predictions/labels length mismatch with test CSV")
    if not np.array_equal(test_df[label_column].to_numpy(), test_labels.astype(int)):
        raise SystemExit("row order mismatch: scored labels != test CSV labels")
    sources = test_df[source_column].to_numpy()
    discovered_sources = sorted(pd.unique(sources))

    per_source = []
    for src in discovered_sources:
        mask = sources == src
        n_src = int(mask.sum())
        if n_src == 0:
            continue
        y, p = test_labels[mask], test_pred[mask]
        s_qwk = float(cohen_kappa_score(y, p, weights="quadratic", labels=labels))
        s_mf1 = float(f1_score(y, p, average="macro", labels=labels, zero_division=0))
        s_acc = float((y == p).mean())
        s_rec = recall_score(y, p, labels=labels, average=None, zero_division=0)
        per_source.append((src, n_src, s_qwk, s_mf1, s_acc, s_rec))
        print(f"  [{src}] n={n_src} QWK={s_qwk:.3f} macroF1={s_mf1:.3f} acc={s_acc:.3f}")

    bin_true = (test_labels > 0).astype(np.int32)
    bin_prob = 1.0 - test_probs[:, 0]
    bin_pred = (bin_prob >= bin_thr).astype(np.int32)

    bin_auroc = float(roc_auc_score(bin_true, bin_prob))
    bin_auprc = float(average_precision_score(bin_true, bin_prob))
    bin_trivial_auprc = float(bin_true.mean())
    bin_f1 = float(f1_score(bin_true, bin_pred, zero_division=0))
    bin_prec = float(precision_score(bin_true, bin_pred, zero_division=0))
    bin_rec = float(recall_score(bin_true, bin_pred, zero_division=0))
    bin_spec = float(recall_score(bin_true, bin_pred, pos_label=0, zero_division=0))

    bin_auroc_ci = bootstrap_ci(_safe(lambda i: roc_auc_score(bin_true[i], bin_prob[i])), n, rng, nb)
    bin_auprc_ci = bootstrap_ci(_safe(lambda i: average_precision_score(bin_true[i], bin_prob[i])), n, rng, nb)
    bin_f1_ci = bootstrap_ci(_safe(lambda i: f1_score(bin_true[i], bin_pred[i], zero_division=0)), n, rng, nb)
    bin_prec_ci = bootstrap_ci(_safe(lambda i: precision_score(bin_true[i], bin_pred[i], zero_division=0)), n, rng, nb)
    bin_rec_ci = bootstrap_ci(_safe(lambda i: recall_score(bin_true[i], bin_pred[i], zero_division=0)), n, rng, nb)
    bin_spec_ci = bootstrap_ci(_safe(lambda i: recall_score(bin_true[i], bin_pred[i], pos_label=0, zero_division=0)), n, rng, nb)
    print(f"binary-collapse: AUROC={bin_auroc:.4f} AUPRC={bin_auprc:.4f} "
          f"(trivial {bin_trivial_auprc:.4f})  @thr={bin_thr:.3f}: F1={bin_f1:.3f} "
          f"P={bin_prec:.3f} R={bin_rec:.3f} Spec={bin_spec:.3f}")

    spec_targets = cfg.get("sensitivity_at_specificity_targets", [0.90, 0.95, 0.99])
    sens_rows = []
    for target in spec_targets:
        thr_s, ach_spec, ach_sens = sensitivity_at_specificity(bin_true, bin_prob, target)

        def sens_at(i, _thr=thr_s):
            pred = (bin_prob[i] >= _thr).astype(np.int32)
            return recall_score(bin_true[i], pred, zero_division=0)

        sens_ci = bootstrap_ci(_safe(sens_at), n, rng, nb)
        sens_rows.append((target, thr_s, ach_spec, ach_sens, sens_ci))
        print(f"  sens@spec>={target:.2f}: thr={thr_s:.4f} achieved_spec={ach_spec:.4f} "
              f"sens={ach_sens:.4f} [{sens_ci[0]:.4f},{sens_ci[1]:.4f}]")

    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap",
                    "class", "source", "n", "comparison_baseline"])

        def W(metric, value, ci=("", ""), n_boot="", cls="", source="", n_="", baseline=""):
            lo = f"{ci[0]:.6f}" if ci[0] != "" else ""
            hi = f"{ci[1]:.6f}" if ci[1] != "" else ""
            w.writerow([metric, f"{value:.6f}", lo, hi, n_boot, cls, source, n_, baseline])

        W("qwk", qwk, qwk_ci, nb)
        W("macro_f1", macro_f1, macro_f1_ci, nb)
        W("micro_f1", micro_f1, micro_f1_ci, nb)
        W("macro_auroc_ovr", macro_auroc, macro_auroc_ci, nb)
        W("trivial_qwk", 0.0, baseline="always-predict-majority")
        W("trivial_macro_f1", trivial_macro_f1, baseline=f"always-predict-class-{majority_class}")
        for c in labels:
            W(f"precision_class_{c}", float(prec_c[c]), cls=c)
            W(f"recall_class_{c}", float(rec_c[c]), cls=c)
            W(f"f1_class_{c}", float(f1_c[c]), cls=c)
            W(f"support_class_{c}", float(support_c[c]), cls=c, n_=int(support_c[c]))
        for src, n_src, s_qwk, s_mf1, s_acc, s_rec in per_source:
            W("qwk", s_qwk, source=src, n_=n_src)
            W("macro_f1", s_mf1, source=src, n_=n_src)
            W("accuracy", s_acc, source=src, n_=n_src)
            for c in labels:
                W(f"recall_class_{c}", float(s_rec[c]), cls=c, source=src, n_=n_src)
        W("binary_auroc", bin_auroc, bin_auroc_ci, nb)
        W("binary_auprc", bin_auprc, bin_auprc_ci, nb,
          baseline=f"trivial_auprc={bin_trivial_auprc:.6f}")
        W("binary_trivial_auprc", bin_trivial_auprc)
        W("binary_f1", bin_f1, bin_f1_ci, nb)
        W("binary_precision", bin_prec, bin_prec_ci, nb)
        W("binary_recall", bin_rec, bin_rec_ci, nb)
        W("binary_specificity", bin_spec, bin_spec_ci, nb)
        W("binary_f1_threshold", bin_thr, baseline="val-tuned binary F1 threshold")
        for target, thr_s, ach_spec, ach_sens, sens_ci in sens_rows:
            W(f"binary_sens_at_spec_{target:.2f}", ach_sens, sens_ci, nb,
              baseline=f"achieved_spec={ach_spec:.6f}")
            W(f"binary_threshold_at_spec_{target:.2f}", thr_s)
    print(f"wrote {res_path}")

    cm_path = run_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        f.write("# 5x5 confusion matrix on combined test (rows=true, cols=predicted)\n")
        f.write("# classes: 0=no_DR, 1=mild, 2=moderate, 3=severe, 4=proliferative\n")
        w = csv.writer(f)
        f.write("# --- raw counts ---\n")
        w.writerow(["true\\pred"] + [f"pred_{c}" for c in labels])
        for c in labels:
            w.writerow([f"true_{c}"] + [int(x) for x in cm[c]])
        f.write("# --- row-normalized (recall per row) ---\n")
        w.writerow(["true\\pred"] + [f"pred_{c}" for c in labels])
        for c in labels:
            w.writerow([f"true_{c}"] + [f"{x:.6f}" for x in cm_rownorm[c]])
    print(f"wrote {cm_path}")

    pred_path = run_dir / "predictions.csv"
    out = {
        "source_dataset": test_df[source_column],
        "eid": test_df["eid"].astype(str),
        "image_path": test_df[path_column],
        "label": test_labels.astype(int),
        "predicted_label": test_pred.astype(int),
    }
    for c in labels:
        out[f"prob_class_{c}"] = test_probs[:, c]
    pd.DataFrame(out).to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
