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
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CFPDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci

CM_HEADER_COMMENTS = [
    "# class 0 = META-PM grade 0 (normal: no myopic macular lesions ONLY; NOT vetted disease-free)",
    "# class 1 = META-PM grade 1 (tessellated fundus)",
    "# class 2 = META-PM grade 2 (diffuse chorioretinal atrophy)",
    "# class 3 = META-PM grade 3 (patchy chorioretinal atrophy)",
    "# class 4 = META-PM grade 4 (macular atrophy)",
]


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
def score_csv(csv_path: str, label_column: str, path_column: str, backbone, head,
              pool: str, img_size: int, device, batch_size: int, num_workers: int,
              amp: bool) -> tuple[np.ndarray, np.ndarray]:
    ds = CFPDataset(csv_path, label_column, path_column,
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
    test_logits, test_labels = score_csv(cfg["test_csv"], label_column, path_column,
                                         backbone, head, cfg["pool"], cfg["img_size"],
                                         device, cfg["batch_size"], cfg["num_workers"], cfg["amp"])
    test_probs = softmax_np(test_logits)
    test_pred = test_logits.argmax(axis=1)
    test_conf = test_probs.max(axis=1)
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
    print(f"test 5-class: QWK={qwk:.4f} [{qwk_ci[0]:.4f},{qwk_ci[1]:.4f}]  "
          f"macroF1={macro_f1:.4f}  microF1/acc={micro_f1:.4f}  macroAUROC={macro_auroc:.4f}")
    print("  trivial baseline QWK = 0.0 (always-majority-class)")

    prec_c = precision_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    rec_c = recall_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    f1_c = f1_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    support_c = np.bincount(test_labels, minlength=num_classes)
    for c in labels:
        print(f"  class {c:2d}: P={prec_c[c]:.3f} R={rec_c[c]:.3f} F1={f1_c[c]:.3f} support={support_c[c]}")

    cm = confusion_matrix(test_labels, test_pred, labels=labels)
    cm_rownorm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap", "class", "support"])

        def W(metric, value, ci=("", ""), n_boot="", cls="", support=""):
            lo = f"{ci[0]:.6f}" if ci[0] != "" else ""
            hi = f"{ci[1]:.6f}" if ci[1] != "" else ""
            w.writerow([metric, f"{value:.6f}", lo, hi, n_boot, cls, support])

        W("qwk", qwk, qwk_ci, nb)
        W("macro_f1", macro_f1, macro_f1_ci, nb)
        W("micro_f1", micro_f1, micro_f1_ci, nb)
        W("macro_auroc_ovr", macro_auroc, macro_auroc_ci, nb)
        W("trivial_qwk", 0.0)
        for c in labels:
            W(f"precision_class_{c}", float(prec_c[c]), cls=c, support=int(support_c[c]))
            W(f"recall_class_{c}", float(rec_c[c]), cls=c, support=int(support_c[c]))
            W(f"f1_class_{c}", float(f1_c[c]), cls=c, support=int(support_c[c]))
            W(f"support_class_{c}", float(support_c[c]), cls=c, support=int(support_c[c]))
    print(f"wrote {res_path}")

    cm_path = run_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        f.write("# 5x5 confusion matrix on test (rows=true, cols=predicted)\n")
        for line in CM_HEADER_COMMENTS:
            f.write(line + "\n")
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

    test_df = pd.read_csv(cfg["test_csv"])
    if len(test_df) != n:
        raise SystemExit(f"row count mismatch: test CSV={len(test_df)} vs scored={n}")
    if not np.array_equal(test_df[label_column].to_numpy(), test_labels.astype(int)):
        raise SystemExit("row order mismatch: scored labels != test CSV labels")
    pred_path = run_dir / "predictions.csv"
    class_labels = cfg.get("class_labels") or [f"grade_{c}" for c in labels]
    out = {
        "image_id": test_df["image_id"].astype(str),
        "image_path": test_df[path_column],
        "label": test_labels.astype(int),
        "predicted_label": test_pred.astype(int),
        "pred_label": [class_labels[i] for i in test_pred],
        "confidence": test_conf,
    }
    for c in labels:
        out[f"prob_class_{c}"] = test_probs[:, c]
    pd.DataFrame(out).to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
