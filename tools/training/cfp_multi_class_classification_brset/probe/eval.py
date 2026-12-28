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
from probe.dataset import MultiLabelDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import (best_f1_threshold, bootstrap_ci, confusion_at_threshold,
                         sensitivity_at_specificity)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CAVEATS = [
    "`normal` is derived (all 13 native pathology cols == 0); clean only within BRSET's disease scope, not a fully vetted disease-free eye.",
    "`retinal_vascular_occlusion` and `retinal_detachment` are generic (not split into branch/central/rhegmatogenous) — different granularity than JSIEC/RFMiD siblings.",
    "Several labels are extremely rare (retinal_vascular_occlusion, retinal_hemorrhage, choroidal_nevus < 0.7% pos-rate); AUPRC and tuned-F1 for these are high-variance.",
    "Single source (BRSET); no per-source breakdown. Cross-dataset generalization is out of scope for this probe.",
    "Diagnostic frozen-backbone probe; thresholds tuned on val only.",
]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", dest="run_name", required=True)
    ap.add_argument("--results-root", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--n-bootstrap", type=int, default=None)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, labels, path_column, backbone, head, pool, img_size, device,
              batch_size, num_workers, amp):
    ds = MultiLabelDataset(csv_path, labels, path_column, transform=build_eval_transform(img_size))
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
    labels = list(cfg["labels"])
    nb = args.n_bootstrap or cfg.get("n_bootstrap", 1000)
    spec_targets = cfg.get("sens_at_spec_targets", [0.95, 0.90])

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"], img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), num_targets=len(labels),
                   hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
    ckpt_path = run_dir / "ckpt_best.pth"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "ckpt_final.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded {ckpt_path.name} from epoch={ckpt['epoch']}")

    t0 = time.time()
    val_logits, val_labels, _ = score_csv(cfg["val_csv"], labels, cfg["path_column"], backbone, head,
                                          cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                          cfg["num_workers"], cfg["amp"])
    val_probs = 1.0 / (1.0 + np.exp(-val_logits))
    logits, test_labels, test_df = score_csv(cfg["test_csv"], labels, cfg["path_column"], backbone, head,
                                             cfg["pool"], cfg["img_size"], device, cfg["batch_size"],
                                             cfg["num_workers"], cfg["amp"])
    probs = 1.0 / (1.0 + np.exp(-logits))
    print(f"scored val={len(val_labels)} test={len(test_labels)} rows in {time.time()-t0:.1f}s")

    thresholds = {}
    for i, t in enumerate(labels):
        yv_all = val_labels[:, i]
        mv = ~np.isnan(yv_all)
        thr, f1 = best_f1_threshold(yv_all[mv].astype(int), val_probs[mv, i])
        thresholds[t] = {"threshold": thr, "val_f1": f1}
    with open(run_dir / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"wrote {run_dir/'thresholds.json'}")

    rng = np.random.default_rng(cfg["seed"])

    results_rows = []

    def add(target, metric, value, lo="", hi="", n="", thr=""):
        results_rows.append([target, metric,
                             f"{value:.6f}" if isinstance(value, float) else value,
                             f"{lo:.6f}" if isinstance(lo, float) else lo,
                             f"{hi:.6f}" if isinstance(hi, float) else hi, n, thr])

    macro = {"auroc": [], "auprc": [], "f1_valthr": [], "f1_0.5": []}

    for i, t in enumerate(labels):
        y_all = test_labels[:, i]
        m = ~np.isnan(y_all)
        y, p = y_all[m].astype(int), probs[m, i]
        trivial = float(y.mean()) if len(y) else float("nan")
        vthr = thresholds[t]["threshold"]
        add(t, "trivial_auprc", trivial)
        add(t, "n_nonnan", str(len(y)))
        add(t, "n_pos", str(int(y.sum())))
        add(t, "val_tuned_threshold", float(vthr))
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
        for st in spec_targets:
            thr_s, ach_spec, ach_sens = sensitivity_at_specificity(y, p, st)
            add(t, f"sensitivity_at_spec_{st:.2f}", ach_sens, "", "", "", f"{thr_s:.4f}")
        tn, fp, fn, tp, rec, spec, prec, f1 = confusion_at_threshold(y, p, vthr)
        add(t, "precision_at_valthr", prec, "", "", "", f"{vthr:.4f}")
        add(t, "recall_at_valthr", rec, "", "", "", f"{vthr:.4f}")
        add(t, "f1_at_valthr", f1, "", "", "", f"{vthr:.4f}")
        for name, v in [("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp)]:
            add(t, f"cm_{name}_at_valthr", str(v), "", "", "", f"{vthr:.4f}")
        macro["f1_valthr"].append(f1)
        tn0, fp0, fn0, tp0, rec0, spec0, prec0, f10 = confusion_at_threshold(y, p, 0.5)
        add(t, "precision_at_0.5", prec0, "", "", "", "0.5")
        add(t, "recall_at_0.5", rec0, "", "", "", "0.5")
        add(t, "f1_at_0.5", f10, "", "", "", "0.5")
        for name, v in [("tn", tn0), ("fp", fp0), ("fn", fn0), ("tp", tp0)]:
            add(t, f"cm_{name}_at_0.5", str(v), "", "", "", "0.5")
        macro["f1_0.5"].append(f10)
        print(f"  {t}: AUROC={auroc:.4f}[{lo_r:.3f},{hi_r:.3f}] AUPRC={auprc:.4f}[{lo_p:.3f},{hi_p:.3f}] "
              f"(triv {trivial:.4f})  F1@vthr({vthr:.3f})={f1:.3f}  F1@0.5={f10:.3f}")

    def mmean(xs):
        return float(np.mean(xs)) if xs else float("nan")
    add("MACRO", "auroc", mmean(macro["auroc"]))
    add("MACRO", "auprc", mmean(macro["auprc"]))
    add("MACRO", "f1_at_valthr", mmean(macro["f1_valthr"]))
    add("MACRO", "f1_at_0.5", mmean(macro["f1_0.5"]))
    print(f"  MACRO: AUROC={mmean(macro['auroc']):.4f} AUPRC={mmean(macro['auprc']):.4f} "
          f"F1@vthr={mmean(macro['f1_valthr']):.4f} F1@0.5={mmean(macro['f1_0.5']):.4f}")

    with open(run_dir / "test_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "metric", "value", "ci_low", "ci_high", "n_bootstrap", "threshold"])
        w.writerows(results_rows)
    print(f"wrote {run_dir/'test_results.csv'}")

    pred_df = pd.DataFrame({
        "patient_id": test_df["patient_id"].astype(str),
        "image_id": test_df["image_id"].astype(str),
        "image_path": test_df[cfg["path_column"]],
    })
    for i, t in enumerate(labels):
        vthr = thresholds[t]["threshold"]
        pred_df[t] = test_df[t]
        pred_df[f"pred_{t}"] = probs[:, i]
        pred_df[f"decision_{t}"] = (probs[:, i] >= vthr).astype(int)
    pred_df.to_csv(run_dir / "predictions.csv", index=False)
    print(f"wrote {run_dir/'predictions.csv'}")

    _plot_grid(run_dir / "per_target_pr_curves.png", labels, test_labels, probs, kind="pr")
    _plot_grid(run_dir / "per_target_roc_curves.png", labels, test_labels, probs, kind="roc")
    print("wrote PR/ROC grids")


def _plot_grid(out_path, labels, labels_arr, probs, kind):
    fig, axes = plt.subplots(3, 4, figsize=(18, 13))
    for i, (t, ax) in enumerate(zip(labels, axes.ravel())):
        y_all = labels_arr[:, i]
        m = ~np.isnan(y_all)
        y, p = y_all[m].astype(int), probs[m, i]
        if len(np.unique(y)) < 2:
            ax.set_title(f"{t} (degenerate)"); ax.axis("off"); continue
        if kind == "pr":
            prec, rec, _ = precision_recall_curve(y, p)
            ax.plot(rec, prec, lw=2, label=f"AUPRC={average_precision_score(y, p):.3f}")
            ax.axhline(y.mean(), ls="--", c="gray", label=f"trivial={y.mean():.3f}")
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        else:
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, lw=2, label=f"AUROC={roc_auc_score(y, p):.3f}")
            ax.plot([0, 1], [0, 1], ls="--", c="gray")
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.set_title(t, fontsize=9)
        ax.legend(loc="lower left" if kind == "roc" else "upper right", fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{'PR' if kind == 'pr' else 'ROC'} curves per label (BRSET id_test, best-val model)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
