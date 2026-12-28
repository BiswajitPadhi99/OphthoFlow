from __future__ import annotations

import argparse
import csv
import json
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
from probe.dataset import MultiLabelDataset, build_eval_transform, target_columns
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import best_f1_threshold, bootstrap_ci, confusion_at_threshold

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", dest="run_name", required=True)
    ap.add_argument("--results-root", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--ckpt", default="ckpt_best_meanAUPRC.pth")
    ap.add_argument("--n-bootstrap", type=int, default=None)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, targets, path_column, backbone, head, pool, img_size, device,
              batch_size, num_workers, amp):
    ds = MultiLabelDataset(csv_path, targets, path_column, transform=build_eval_transform(img_size))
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


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    args = parse_args()
    run_dir = Path(args.results_root) / args.run_name
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    targets = list(cfg["targets"])
    nb = args.n_bootstrap or cfg.get("n_bootstrap", 1000)

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"], img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), num_targets=len(targets),
                   hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
    ckpt = torch.load(run_dir / args.ckpt, map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded {args.ckpt} from epoch={ckpt['epoch']} (val mean AUPRC={ckpt.get('val_auprc_mean')})")

    t0 = time.time()
    val_logits, val_labels, _ = score_csv(cfg["val_csv"], targets, cfg["path_column"], backbone, head,
                                          cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                          cfg["num_workers"], cfg["amp"])
    logits, labels, test_df = score_csv(cfg["test_csv"], targets, cfg["path_column"], backbone, head,
                                        cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                        cfg["num_workers"], cfg["amp"])
    val_probs = _sigmoid(val_logits)
    probs = _sigmoid(logits)
    print(f"scored val={len(val_labels)} + test={len(labels)} rows in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(cfg["seed"])

    val_thresholds = {}
    for i, t in enumerate(targets):
        yv = val_labels[:, i].astype(int)
        pv = val_probs[:, i]
        thr, f1 = best_f1_threshold(yv, pv)
        val_thresholds[t] = {"threshold": thr, "val_f1": f1}
    with open(run_dir / "thresholds.json", "w") as f:
        json.dump(val_thresholds, f, indent=2)
    print(f"wrote {run_dir/'thresholds.json'}")

    results_rows = []

    def add(target, metric, value, lo="", hi="", n="", thr=""):
        results_rows.append([target, metric,
                             f"{value:.6f}" if isinstance(value, float) else value,
                             f"{lo:.6f}" if isinstance(lo, float) else lo,
                             f"{hi:.6f}" if isinstance(hi, float) else hi, n, thr])

    macro = {"auroc": [], "auprc": [], "f1_tuned": [], "f1_0.5": [],
             "prec_tuned": [], "rec_tuned": [], "prec_0.5": [], "rec_0.5": []}

    for i, t in enumerate(targets):
        y = labels[:, i].astype(int)
        p = probs[:, i]
        trivial = float(y.mean()) if len(y) else float("nan")
        thr_tuned = val_thresholds[t]["threshold"]
        add(t, "trivial_auprc", trivial)
        add(t, "n", str(len(y)))
        add(t, "n_pos", str(int(y.sum())))
        add(t, "val_tuned_threshold", thr_tuned)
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
        for tag, thr in [("tuned", thr_tuned), ("0.5", 0.5)]:
            tn, fp, fn, tp, recall, spec, prec, f1 = confusion_at_threshold(y, p, thr)
            add(t, f"precision_{tag}", prec, "", "", "", f"{thr:.4f}")
            add(t, f"recall_{tag}", recall, "", "", "", f"{thr:.4f}")
            add(t, f"specificity_{tag}", spec, "", "", "", f"{thr:.4f}")
            add(t, f"f1_{tag}", f1, "", "", "", f"{thr:.4f}")
            for name, v in [("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp)]:
                add(t, f"cm_{name}_{tag}", str(v), "", "", "", f"{thr:.4f}")
            macro[f"f1_{tag}"].append(f1)
            macro[f"prec_{tag}"].append(prec)
            macro[f"rec_{tag}"].append(recall)
        print(f"  {t}: AUROC={auroc:.3f}[{lo_r:.3f},{hi_r:.3f}] AUPRC={auprc:.3f}[{lo_p:.3f},{hi_p:.3f}] "
              f"(triv {trivial:.3f})  thr*={thr_tuned:.3f}")

    def mmean(key):
        vals = macro[key]
        return float(np.mean(vals)) if vals else float("nan")
    for key in macro:
        add("MACRO_MEAN", key, mmean(key))

    with open(run_dir / "test_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "metric", "value", "ci_low", "ci_high", "n_bootstrap", "threshold"])
        w.writerows(results_rows)
    print(f"wrote {run_dir/'test_results.csv'}")
    print(f"  MACRO: AUROC={mmean('auroc'):.3f} AUPRC={mmean('auprc'):.3f} "
          f"F1(tuned)={mmean('f1_tuned'):.3f} F1(0.5)={mmean('f1_0.5'):.3f}")

    tcols = target_columns(targets)
    pred_df = pd.DataFrame({
        "image_id": test_df["image_id"].astype(str),
        "image_path": test_df[cfg["path_column"]],
    })
    for i, t in enumerate(targets):
        pred_df[tcols[i]] = test_df[tcols[i]]
        pred_df[f"pred_{t}"] = probs[:, i]
        thr_t = val_thresholds[t]["threshold"]
        pred_df[f"decision_{t}"] = (probs[:, i] >= thr_t).astype(int)
    pred_df.to_csv(run_dir / "predictions.csv", index=False)
    print(f"wrote {run_dir/'predictions.csv'}")

    _plot_grid(run_dir / "per_target_pr_curves.png", targets, labels, probs, kind="pr")
    _plot_grid(run_dir / "per_target_roc_curves.png", targets, labels, probs, kind="roc")
    print("wrote PR/ROC grids")


def _plot_grid(out_path, targets, labels, probs, kind):
    n = len(targets)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, t in enumerate(targets):
        ax = axes[i]
        y = labels[:, i].astype(int)
        p = probs[:, i]
        if len(np.unique(y)) < 2:
            ax.set_title(f"{t} (degenerate)", fontsize=8); ax.axis("off"); continue
        if kind == "pr":
            prec, rec, _ = precision_recall_curve(y, p)
            ax.plot(rec, prec, lw=1.5, label=f"AP={average_precision_score(y, p):.2f}")
            ax.axhline(y.mean(), ls="--", c="gray", lw=1, label=f"triv={y.mean():.2f}")
            ax.set_xlabel("Recall", fontsize=7); ax.set_ylabel("Precision", fontsize=7)
        else:
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, lw=1.5, label=f"AUC={roc_auc_score(y, p):.2f}")
            ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
            ax.set_xlabel("FPR", fontsize=7); ax.set_ylabel("TPR", fontsize=7)
        ax.set_title(t, fontsize=7)
        ax.legend(loc="lower left" if kind == "roc" else "upper right", fontsize=6)
        ax.grid(alpha=0.3); ax.tick_params(labelsize=6)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{'PR' if kind == 'pr' else 'ROC'} curves per label (id_test, best-val ckpt)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
