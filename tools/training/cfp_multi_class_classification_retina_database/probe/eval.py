from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import (BINARY_COLUMNS, GLAUCOMA_COLUMN, RetinaSLODataset,
                           build_eval_transform)
from probe.model import (GLAUCOMA_SLICE, N_BINARY, N_GLAUCOMA_CLASSES, MLPHead,
                         build_backbone, head_in_dim, pool_features)
from probe.utils import (binary_report_at_threshold, bootstrap_ci, f1_max_threshold,
                         glaucoma_metrics)

GLAUCOMA_CLASS_NAMES = ["negative", "suspicious", "definite"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="results/<run_name>/")
    ap.add_argument("--n_bootstrap", type=int, default=None)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, path_column, backbone, head, pool, img_size, device,
              batch_size, num_workers, amp):
    ds = RetinaSLODataset(csv_path, path_column, transform=build_eval_transform(img_size))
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


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax_np(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    nb = args.n_bootstrap or cfg.get("n_bootstrap", 1000)

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"], img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  selection_score={ckpt.get('selection_score')}")

    t0 = time.time()
    val_logits, val_labels, _ = score_csv(cfg["val_csv"], cfg["path_column"], backbone, head,
                                          cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                          cfg["num_workers"], cfg["amp"])
    test_logits, test_labels, test_df = score_csv(cfg["test_csv"], cfg["path_column"], backbone, head,
                                                  cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                                  cfg["num_workers"], cfg["amp"])
    print(f"scored val={len(val_labels)} test={len(test_labels)} rows in {time.time()-t0:.1f}s")

    val_bin_probs = sigmoid_np(val_logits[:, :N_BINARY])
    test_bin_probs = sigmoid_np(test_logits[:, :N_BINARY])
    test_glaucoma_probs = softmax_np(test_logits[:, GLAUCOMA_SLICE])

    rng = np.random.default_rng(cfg["seed"])
    results_rows = []

    def add(group, label, metric, value, lo="", hi="", n="", thr="", extra=""):
        results_rows.append([group, label, metric,
                             f"{value:.6f}" if isinstance(value, float) else value,
                             f"{lo:.6f}" if isinstance(lo, float) else lo,
                             f"{hi:.6f}" if isinstance(hi, float) else hi, n, thr, extra])

    tuned_thresholds = {}
    for i, c in enumerate(BINARY_COLUMNS):
        vm = ~np.isnan(val_labels[:, i])
        vy, vp = val_labels[vm, i].astype(int), val_bin_probs[vm, i]
        thr = f1_max_threshold(vy, vp)
        tuned_thresholds[c] = thr

        tm = ~np.isnan(test_labels[:, i])
        y, p = test_labels[tm, i].astype(int), test_bin_probs[tm, i]
        trivial = float(y.mean()) if len(y) else float("nan")
        add("binary", c, "trivial_auprc", trivial)
        add("binary", c, "n_nonnan", str(len(y)))
        add("binary", c, "n_pos", str(int(y.sum())))
        add("binary", c, "val_tuned_threshold", thr)
        if len(np.unique(y)) < 2:
            add("binary", c, "auroc", "nan"); add("binary", c, "auprc", "nan")
            print(f"  binary {c}: degenerate (single class on test)")
            continue
        auroc = float(roc_auc_score(y, p))
        auprc = float(average_precision_score(y, p))
        lo_r, hi_r = bootstrap_ci(lambda idx: roc_auc_score(y[idx], p[idx]), len(y), rng, nb)
        lo_p, hi_p = bootstrap_ci(lambda idx: average_precision_score(y[idx], p[idx]), len(y), rng, nb)
        add("binary", c, "auroc", auroc, lo_r, hi_r, nb)
        add("binary", c, "auprc", auprc, lo_p, hi_p, nb)
        for tag, t in [("tuned", thr), ("0.5", 0.5)]:
            rep = binary_report_at_threshold(y, p, t)
            add("binary", c, f"precision@{tag}", rep["precision"], "", "", "", f"{t:.4f}")
            add("binary", c, f"recall@{tag}", rep["recall"], "", "", "", f"{t:.4f}")
            add("binary", c, f"specificity@{tag}", rep["specificity"], "", "", "", f"{t:.4f}")
            add("binary", c, f"f1@{tag}", rep["f1"], "", "", "", f"{t:.4f}")
            for k in ("tn", "fp", "fn", "tp"):
                add("binary", c, f"cm_{k}@{tag}", str(rep[k]), "", "", "", f"{t:.4f}")
        print(f"  binary {c}: AUROC={auroc:.4f}[{lo_r:.3f},{hi_r:.3f}] AUPRC={auprc:.4f}[{lo_p:.3f},{hi_p:.3f}] "
              f"(triv {trivial:.4f})  tuned_thr={thr:.3f}")

    g_all = test_labels[:, N_BINARY]
    gmask = ~np.isnan(g_all)
    g_true = g_all[gmask].astype(int)
    g_probs = test_glaucoma_probs[gmask]
    g_pred = g_probs.argmax(axis=1)
    gm = glaucoma_metrics(g_true, g_pred, g_probs, N_GLAUCOMA_CLASSES)
    add("glaucoma", "glaucoma", "n_nonnan", str(len(g_true)))
    add("glaucoma", "glaucoma", "class_counts", str(np.bincount(g_true, minlength=N_GLAUCOMA_CLASSES).tolist()))
    labels3 = list(range(N_GLAUCOMA_CLASSES))

    def _safe(fn):
        try:
            return fn()
        except Exception:
            return float("nan")

    qwk_ci = bootstrap_ci(lambda idx: _safe(lambda: cohen_kappa_score(g_true[idx], g_pred[idx],
                          weights="quadratic", labels=labels3)), len(g_true), rng, nb)
    f1_ci = bootstrap_ci(lambda idx: _safe(lambda: f1_score(g_true[idx], g_pred[idx],
                         average="macro", labels=labels3, zero_division=0)), len(g_true), rng, nb)
    auroc_ci = bootstrap_ci(lambda idx: _safe(lambda: roc_auc_score(g_true[idx], g_probs[idx],
                            multi_class="ovr", average="macro", labels=labels3)), len(g_true), rng, nb)
    add("glaucoma", "glaucoma", "qwk", gm["qwk"], qwk_ci[0], qwk_ci[1], nb)
    add("glaucoma", "glaucoma", "macro_f1", gm["macro_f1"], f1_ci[0], f1_ci[1], nb)
    add("glaucoma", "glaucoma", "accuracy", gm["accuracy"])
    if gm["macro_auroc_ovr"] is not None:
        add("glaucoma", "glaucoma", "macro_auroc_ovr", gm["macro_auroc_ovr"], auroc_ci[0], auroc_ci[1], nb)
    else:
        add("glaucoma", "glaucoma", "macro_auroc_ovr", "nan")
    add("glaucoma", "glaucoma", "trivial_qwk", 0.0)
    print(f"  glaucoma: QWK={gm['qwk']:.4f}[{qwk_ci[0]:.3f},{qwk_ci[1]:.3f}] macroF1={gm['macro_f1']:.4f} "
          f"acc={gm['accuracy']:.4f} macroAUROC={gm['macro_auroc_ovr']}")

    with open(run_dir / "test_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "label", "metric", "value", "ci_low", "ci_high",
                    "n_bootstrap", "threshold", "extra"])
        w.writerows(results_rows)
    print(f"wrote {run_dir/'test_results.csv'}")

    cm = confusion_matrix(g_true, g_pred, labels=labels3)
    cm_rownorm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    with open(run_dir / "glaucoma_confusion_matrix.csv", "w", newline="") as f:
        f.write("# 3x3 glaucoma confusion (rows=true, cols=pred); 0=negative 1=suspicious 2=definite\n")
        w = csv.writer(f)
        f.write("# --- raw counts ---\n")
        w.writerow(["true\\pred"] + [f"pred_{n}" for n in GLAUCOMA_CLASS_NAMES])
        for c in labels3:
            w.writerow([f"true_{GLAUCOMA_CLASS_NAMES[c]}"] + [int(x) for x in cm[c]])
        f.write("# --- row-normalized ---\n")
        w.writerow(["true\\pred"] + [f"pred_{n}" for n in GLAUCOMA_CLASS_NAMES])
        for c in labels3:
            w.writerow([f"true_{GLAUCOMA_CLASS_NAMES[c]}"] + [f"{x:.6f}" for x in cm_rownorm[c]])
    print(f"wrote {run_dir/'glaucoma_confusion_matrix.csv'}")

    with open(run_dir / "thresholds.json", "w") as f:
        json.dump({"binary_f1max_on_val": tuned_thresholds,
                   "note": "per-label F1-max threshold tuned on val.csv, applied to id_test"}, f, indent=2)
    print(f"wrote {run_dir/'thresholds.json'}")

    out = {
        "image_id": test_df["image_id"].astype(str),
        "eye_id": test_df["eye_id"].astype(str),
        "image_path": test_df[cfg["path_column"]],
    }
    for i, c in enumerate(BINARY_COLUMNS):
        out[c] = test_df[c]
        out[f"prob_{c}"] = test_bin_probs[:, i]
        thr = tuned_thresholds[c]
        out[f"pred_{c}"] = (test_bin_probs[:, i] >= thr).astype(int)
        out[f"threshold_{c}"] = thr
    out[GLAUCOMA_COLUMN] = test_df[GLAUCOMA_COLUMN]
    for cls in range(N_GLAUCOMA_CLASSES):
        out[f"prob_glaucoma_{GLAUCOMA_CLASS_NAMES[cls]}"] = test_glaucoma_probs[:, cls]
    out["pred_glaucoma"] = test_glaucoma_probs.argmax(axis=1)
    out["conf_glaucoma"] = test_glaucoma_probs.max(axis=1)
    pd.DataFrame(out).to_csv(run_dir / "predictions.csv", index=False)
    print(f"wrote {run_dir/'predictions.csv'}")


if __name__ == "__main__":
    main()
