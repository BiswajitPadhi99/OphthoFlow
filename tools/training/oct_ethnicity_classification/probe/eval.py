from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import EthnicityDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path: str, label_column: str, remap_offset: int, backbone, head, pool: str,
              img_size: int, device, batch_size: int, num_workers: int,
              amp: bool) -> tuple[np.ndarray, np.ndarray]:
    ds = EthnicityDataset(csv_path, label_column, transform=build_eval_transform(img_size),
                          label_remap_offset=remap_offset)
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


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    oh = np.zeros((y.shape[0], k), dtype=np.int32)
    oh[np.arange(y.shape[0]), y.astype(int)] = 1
    return oh


def write_confusion_png(cm: np.ndarray, class_names: list[str], png_path: Path,
                        normalize: bool, title: str) -> None:
    if normalize:
        data = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        vmax = 1.0
        cell = lambda i, j: f"{data[i, j]:.2f}\n(n={cm[i, j]})"
    else:
        data = cm.astype(float)
        vmax = float(cm.max()) if cm.max() > 0 else 1.0
        cell = lambda i, j: f"{int(cm[i, j])}"
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    im = ax.imshow(data, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           xlabel="Predicted (self-reported UKB category)", ylabel="Actual (self-reported UKB category)",
           title=title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cell(i, j), ha="center", va="center",
                    color="white" if data[i, j] > 0.5 * vmax else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    label_column = cfg["label_column"]
    num_classes = int(cfg["num_classes"])
    class_names = cfg.get("class_names", [str(i) for i in range(num_classes)])
    remap_offset = int(cfg.get("label_remap_offset", 0))

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), num_classes=num_classes,
                   hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  val_macro_f1={ckpt['val_macro_f1']:.4f}")

    t0 = time.time()
    test_logits, test_labels = score_csv(cfg["test_csv"], label_column, remap_offset, backbone, head,
                                         cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                         cfg["num_workers"], cfg["amp"])
    exp = np.exp(test_logits - test_logits.max(axis=1, keepdims=True))
    test_probs = exp / exp.sum(axis=1, keepdims=True)
    test_pred = test_probs.argmax(axis=1).astype(np.int32)
    test_labels = test_labels.astype(int)
    test_oh = _one_hot(test_labels, num_classes)
    n = len(test_labels)
    nb = args.n_bootstrap
    print(f"test: scored {n} rows in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(cfg["seed"])

    overall = {
        "accuracy": (
            float(accuracy_score(test_labels, test_pred)),
            lambda i: accuracy_score(test_labels[i], test_pred[i]),
        ),
        "balanced_accuracy": (
            float(balanced_accuracy_score(test_labels, test_pred)),
            lambda i: balanced_accuracy_score(test_labels[i], test_pred[i]),
        ),
        "macro_f1": (
            float(f1_score(test_labels, test_pred, average="macro", zero_division=0)),
            lambda i: f1_score(test_labels[i], test_pred[i], average="macro", zero_division=0),
        ),
        "micro_f1": (
            float(f1_score(test_labels, test_pred, average="micro", zero_division=0)),
            lambda i: f1_score(test_labels[i], test_pred[i], average="micro", zero_division=0),
        ),
        "auroc_macro_ovr": (
            float(roc_auc_score(test_labels, test_probs, multi_class="ovr", average="macro")),
            lambda i: roc_auc_score(test_labels[i], test_probs[i], multi_class="ovr", average="macro"),
        ),
        "auprc_macro_ovr": (
            float(average_precision_score(test_oh, test_probs, average="macro")),
            lambda i: average_precision_score(test_oh[i], test_probs[i], average="macro"),
        ),
    }
    overall_cis = {}
    for name, (val, fn) in overall.items():
        ci_lo, ci_hi = bootstrap_ci(fn, n, rng, nb)
        overall_cis[name] = (val, ci_lo, ci_hi)
        print(f"  {name:24s} = {val:.4f}  CI=[{ci_lo:.4f}, {ci_hi:.4f}]")

    majority = int(np.bincount(test_labels).argmax())
    trivial_acc_majority = float((test_labels == majority).mean())
    trivial_macro_f1_uniform = 1.0 / num_classes
    trivial_auroc_random = 0.5
    trivial_auprc_majority = float(test_oh.mean(axis=0).mean())
    print(f"  trivial_acc_majority      = {trivial_acc_majority:.4f}  (class={class_names[majority]})")
    print(f"  trivial_macro_f1_uniform  = {trivial_macro_f1_uniform:.4f}")
    print(f"  trivial_auroc_random      = {trivial_auroc_random:.4f}")
    print(f"  trivial_auprc_majority    = {trivial_auprc_majority:.4f}")

    per_class_rows = []
    for c in range(num_classes):
        y_bin = (test_labels == c).astype(int)
        pred_bin = (test_pred == c).astype(int)
        support = int(y_bin.sum())
        prec = float(precision_score(y_bin, pred_bin, zero_division=0))
        rec = float(recall_score(y_bin, pred_bin, zero_division=0))
        f1 = float(f1_score(y_bin, pred_bin, zero_division=0))
        if 0 < y_bin.sum() < n:
            auroc_c = float(roc_auc_score(y_bin, test_probs[:, c]))
            auprc_c = float(average_precision_score(y_bin, test_probs[:, c]))
        else:
            auroc_c = float("nan")
            auprc_c = float("nan")
        trivial_auprc_c = float(y_bin.mean())
        name = class_names[c]
        print(f"  class {c} ({name}): support={support}  P={prec:.3f}  R={rec:.3f}  "
              f"F1={f1:.3f}  AUROC={auroc_c:.3f}  AUPRC={auprc_c:.3f}  trivial_AUPRC={trivial_auprc_c:.3f}")
        per_class_rows.append(("precision", name, f"{prec:.6f}"))
        per_class_rows.append(("recall", name, f"{rec:.6f}"))
        per_class_rows.append(("f1", name, f"{f1:.6f}"))
        per_class_rows.append(("support", name, str(support)))
        per_class_rows.append(("auroc_ovr", name, f"{auroc_c:.6f}"))
        per_class_rows.append(("auprc_ovr", name, f"{auprc_c:.6f}"))
        per_class_rows.append(("trivial_auprc_ovr", name, f"{trivial_auprc_c:.6f}"))

    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "class", "value", "ci_low", "ci_high", "n_bootstrap", "n_samples"])
        for name, (val, ci_lo, ci_hi) in overall_cis.items():
            w.writerow([name, "overall", f"{val:.6f}", f"{ci_lo:.6f}", f"{ci_hi:.6f}", nb, n])
        w.writerow(["acc_majority", "trivial", f"{trivial_acc_majority:.6f}", "", "", "", n])
        w.writerow(["macro_f1_uniform", "trivial", f"{trivial_macro_f1_uniform:.6f}", "", "", "", n])
        w.writerow(["auroc_random", "trivial", f"{trivial_auroc_random:.6f}", "", "", "", n])
        w.writerow(["auprc_majority", "trivial", f"{trivial_auprc_majority:.6f}", "", "", "", n])
        for metric, cls_name, val in per_class_rows:
            w.writerow([metric, cls_name, val, "", "", "", ""])
    print(f"wrote {res_path}")

    cm = confusion_matrix(test_labels, test_pred, labels=list(range(num_classes)))
    cm_path = run_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + [f"pred_{name}" for name in class_names])
        for i, row in enumerate(cm):
            w.writerow([f"actual_{class_names[i]}"] + [int(v) for v in row])
    print(f"wrote {cm_path}")

    write_confusion_png(cm, class_names, run_dir / "confusion_matrix_recall.png",
                        normalize=True, title="Confusion matrix (row-normalized recall)")
    write_confusion_png(cm, class_names, run_dir / "confusion_matrix_counts.png",
                        normalize=False, title="Confusion matrix (raw counts)")
    print(f"wrote {run_dir/'confusion_matrix_recall.png'} and {run_dir/'confusion_matrix_counts.png'}")

    test_df = pd.read_csv(cfg["test_csv"])
    if len(test_df) != n:
        raise SystemExit("predictions/labels length mismatch with test CSV")
    remapped = (test_df[label_column].astype(int) + remap_offset).to_numpy()
    if not np.array_equal(remapped, test_labels):
        raise SystemExit("row order mismatch: scored labels != remapped test CSV labels")
    pred_path = run_dir / "predictions.csv"
    out = pd.DataFrame({
        "eid": test_df["eid"].astype(int),
        "filepath": test_df["filepath"],
        "label": test_labels.astype(int),
        "pred": test_pred.astype(int),
    })
    for c, name in enumerate(class_names):
        out[f"prob_{name}"] = test_probs[:, c]
    out.to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
