from __future__ import annotations

import argparse
import csv
import math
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
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import (MultiLabelDataset, build_eval_transform, label_columns,
                           positive_rate_per_target)
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import (bootstrap_ci, confusion_at_threshold, optimal_f1_threshold,
                         save_json, write_readme)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", dest="run_name", required=True)
    ap.add_argument("--results-root", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--n-bootstrap", type=int, default=None)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, label_cols, path_column, backbone, head, pool, img_size, device,
              batch_size, num_workers, amp):
    ds = MultiLabelDataset(csv_path, label_cols, path_column, transform=build_eval_transform(img_size))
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


def main():
    args = parse_args()
    run_dir = Path(args.results_root) / args.run_name
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    label_cols = label_columns(cfg["test_csv"])
    nb = args.n_bootstrap or cfg.get("n_bootstrap", 1000)
    T = len(label_cols)

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"], img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), num_targets=T,
                   hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
    ckpt_path = run_dir / "ckpt_best.pth"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "ckpt_final.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded {ckpt_path.name} from epoch={ckpt['epoch']} (val_auprc_mean={ckpt.get('val_auprc_mean')})")

    t0 = time.time()
    val_logits, val_labels, _ = score_csv(cfg["val_csv"], label_cols, cfg["path_column"], backbone, head,
                                          cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                          cfg["num_workers"], cfg["amp"])
    test_logits, test_labels, test_df = score_csv(cfg["test_csv"], label_cols, cfg["path_column"], backbone, head,
                                                  cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                                  cfg["num_workers"], cfg["amp"])
    val_probs = 1.0 / (1.0 + np.exp(-val_logits))
    test_probs = 1.0 / (1.0 + np.exp(-test_logits))
    print(f"scored val={len(val_labels)} test={len(test_labels)} rows in {time.time()-t0:.1f}s")

    thresholds = {}
    for i, t in enumerate(label_cols):
        yv_all = val_labels[:, i]
        mv = ~np.isnan(yv_all)
        yv, pv = yv_all[mv].astype(int), val_probs[mv, i]
        thr, f1 = optimal_f1_threshold(yv, pv)
        thresholds[t] = thr
    save_json(thresholds, run_dir / "thresholds.json")
    print(f"wrote {run_dir/'thresholds.json'}")

    rng = np.random.default_rng(cfg["seed"])

    results_rows = []

    def add(target, metric, value, lo="", hi="", n="", thr=""):
        results_rows.append([target, metric,
                             f"{value:.6f}" if isinstance(value, float) else value,
                             f"{lo:.6f}" if isinstance(lo, float) else lo,
                             f"{hi:.6f}" if isinstance(hi, float) else hi, n, thr])

    macro = {"auroc": [], "auprc": [], "f1_at_tuned": [], "f1_at_0.5": []}

    for i, t in enumerate(label_cols):
        y_all = test_labels[:, i]
        m = ~np.isnan(y_all)
        y, p = y_all[m].astype(int), test_probs[m, i]
        trivial = float(y.mean()) if len(y) else float("nan")
        thr = thresholds[t]
        add(t, "trivial_auprc", trivial)
        add(t, "n_nonnan", str(len(y)))
        add(t, "n_pos", str(int(y.sum())))
        add(t, "tuned_threshold", thr)
        if len(np.unique(y)) < 2:
            add(t, "auroc", "nan"); add(t, "auprc", "nan")
            continue
        auroc = float(roc_auc_score(y, p))
        auprc = float(average_precision_score(y, p))
        lo_r, hi_r = bootstrap_ci(y, p, roc_auc_score, rng, nb)
        lo_p, hi_p = bootstrap_ci(y, p, average_precision_score, rng, nb)
        add(t, "auroc", auroc, lo_r, hi_r, nb)
        add(t, "auprc", auprc, lo_p, hi_p, nb)
        macro["auroc"].append(auroc); macro["auprc"].append(auprc)

        for tag, th in [("tuned", thr), ("0.5", 0.5)]:
            tn, fp, fn, tp, recall, spec, prec, f1 = confusion_at_threshold(y, p, th)
            add(t, f"precision_at_{tag}", prec, "", "", "", f"{th:.4f}")
            add(t, f"recall_at_{tag}", recall, "", "", "", f"{th:.4f}")
            add(t, f"specificity_at_{tag}", spec, "", "", "", f"{th:.4f}")
            add(t, f"f1_at_{tag}", f1, "", "", "", f"{th:.4f}")
            for name, v in [("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp)]:
                add(t, f"cm_{name}_at_{tag}", str(v), "", "", "", f"{th:.4f}")
            macro[f"f1_at_{tag}"].append(f1)
        print(f"  {t}: AUROC={auroc:.4f}[{lo_r:.3f},{hi_r:.3f}] AUPRC={auprc:.4f}[{lo_p:.3f},{hi_p:.3f}] "
              f"(triv {trivial:.4f})  thr={thr:.3f}")

    for metric, vals in macro.items():
        mv = float(np.mean(vals)) if vals else float("nan")
        add("__macro__", metric, mv if not math.isnan(mv) else "nan", "", "", "", "")

    with open(run_dir / "test_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "metric", "value", "ci_low", "ci_high", "n_bootstrap", "threshold"])
        w.writerows(results_rows)
    print(f"wrote {run_dir/'test_results.csv'}")

    pred_df = pd.DataFrame({
        "image_id": test_df["image_id"].astype(str),
        "image_path": test_df[cfg["path_column"]],
    })
    for i, t in enumerate(label_cols):
        pred_df[t] = test_df[t]
        pred_df[f"pred_{t}"] = test_probs[:, i]
        pred_df[f"decision_{t}"] = (test_probs[:, i] >= thresholds[t]).astype(int)
    pred_df.to_csv(run_dir / "predictions.csv", index=False)
    print(f"wrote {run_dir/'predictions.csv'}")

    _plot_grid(run_dir / "per_target_pr_curves.png", label_cols, test_labels, test_probs, kind="pr")
    _plot_grid(run_dir / "per_target_roc_curves.png", label_cols, test_labels, test_probs, kind="roc")
    print("wrote PR/ROC grids")

    trivial = {t: float(r) for t, r in
               zip(label_cols, positive_rate_per_target(cfg["train_csv"], label_cols))}
    split_counts = {
        "train": int(len(pd.read_csv(cfg["train_csv"], usecols=["image_id"]))),
        "val": int(len(val_labels)),
        "test": int(len(test_labels)),
    }
    write_readme(PROJECT_ROOT, args.run_name, label_cols, str(Path(cfg["train_csv"]).parent),
                 split_counts, trivial, thresholds)
    print(f"wrote {PROJECT_ROOT/'README.md'}")


def _plot_grid(out_path, targets, labels, probs, kind):
    n = len(targets)
    ncol = 5
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for i, t in enumerate(targets):
        ax = axes[i]
        y_all = labels[:, i]
        m = ~np.isnan(y_all)
        y, p = y_all[m].astype(int), probs[m, i]
        if len(np.unique(y)) < 2:
            ax.set_title(f"{t}\n(degenerate)", fontsize=7); ax.axis("off"); continue
        if kind == "pr":
            prec, rec, _ = precision_recall_curve(y, p)
            ax.plot(rec, prec, lw=1.5, label=f"AP={average_precision_score(y, p):.2f}")
            ax.axhline(y.mean(), ls="--", c="gray", lw=0.8)
            ax.set_xlabel("Recall", fontsize=7); ax.set_ylabel("Precision", fontsize=7)
        else:
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, lw=1.5, label=f"AUC={roc_auc_score(y, p):.2f}")
            ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=0.8)
            ax.set_xlabel("FPR", fontsize=7); ax.set_ylabel("TPR", fontsize=7)
        ax.set_title(t, fontsize=7); ax.legend(loc="lower left" if kind == "roc" else "upper right", fontsize=6)
        ax.grid(alpha=0.3); ax.tick_params(labelsize=6)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{'PR' if kind == 'pr' else 'ROC'} curves per label (id_test, best-val)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
