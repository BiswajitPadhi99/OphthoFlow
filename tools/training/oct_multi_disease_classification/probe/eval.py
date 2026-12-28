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
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import MultiDiseaseDataset, build_eval_transform, target_columns
from probe.model import MultiDiseaseProbe, build_backbone
from probe.utils import bootstrap_ci, confusion_at_threshold, sensitivity_at_specificity
from torch.utils.data import DataLoader


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=None)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, targets, path_column, model, img_size, device, batch_size, num_workers):
    ds = MultiDiseaseDataset(csv_path, targets, path_column, transform=build_eval_transform(img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=True, drop_last=False)
    model.eval()
    all_logits, all_labels = [], []
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(lbls.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels), ds.df


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    targets = list(cfg["targets"])
    source_column = cfg["source_column"]
    path_column = cfg["path_column"]
    nb = args.n_bootstrap or cfg.get("n_bootstrap", 1000)
    spec_targets = cfg.get("sensitivity_at_specificity_targets", [0.90, 0.95])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    model = MultiDiseaseProbe(backbone, num_targets=len(targets), pool=cfg["pool"],
                              hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"],
                              amp=cfg["amp"]).to(device)
    ckpt = torch.load(run_dir / "ckpt_final.pth", map_location=device, weights_only=False)
    model.head.load_state_dict(ckpt["head_state"])
    print(f"loaded ckpt_final.pth (epoch={ckpt['epoch']})")

    t0 = time.time()
    logits, labels, test_df = score_csv(cfg["test_csv"], targets, path_column, model,
                                        cfg["img_size"], device, cfg["batch_size"], cfg["num_workers"])
    probs = 1.0 / (1.0 + np.exp(-logits))
    print(f"scored {len(labels)} test rows in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(cfg["seed"])
    results_rows = []

    def add(target, metric, value, lo="", hi="", n="", thr=""):
        results_rows.append([target, metric,
                             f"{value:.6f}" if isinstance(value, float) else value,
                             f"{lo:.6f}" if isinstance(lo, float) else lo,
                             f"{hi:.6f}" if isinstance(hi, float) else hi, n, thr])

    for i, t in enumerate(targets):
        y = labels[:, i].astype(int)
        p = probs[:, i]
        trivial = float(y.mean()) if len(y) else float("nan")
        add(t, "trivial_auprc", trivial)
        add(t, "n", str(len(y)))
        add(t, "n_pos", str(int(y.sum())))
        if len(np.unique(y)) < 2:
            add(t, "auroc", "nan"); add(t, "auprc", "nan")
            print(f"  {t}: degenerate (single class in test, n_pos={int(y.sum())}) — no AUROC/AUPRC")
            continue
        auroc = float(roc_auc_score(y, p))
        auprc = float(average_precision_score(y, p))
        lo_r, hi_r = bootstrap_ci(y, p, roc_auc_score, rng, nb)
        lo_p, hi_p = bootstrap_ci(y, p, average_precision_score, rng, nb)
        add(t, "auroc", auroc, lo_r, hi_r, nb)
        add(t, "auprc", auprc, lo_p, hi_p, nb)
        for st in spec_targets:
            thr_s, ach_spec, ach_sens = sensitivity_at_specificity(y, p, st)
            add(t, f"sensitivity_at_spec_{st:.2f}", ach_sens, "", "", "", f"{thr_s:.4f}")
            add(t, f"achieved_specificity_at_spec_{st:.2f}", ach_spec, "", "", "", f"{thr_s:.4f}")
        tn, fp, fn, tp, recall, spec, prec = confusion_at_threshold(y, p, 0.5)
        add(t, "sensitivity_at_0.5", recall, "", "", "", "0.5")
        add(t, "specificity_at_0.5", spec, "", "", "", "0.5")
        add(t, "precision_at_0.5", prec, "", "", "", "0.5")
        for name, v in [("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp)]:
            add(t, f"cm_{name}_at_0.5", str(v), "", "", "", "0.5")
        print(f"  {t}: AUROC={auroc:.4f}[{lo_r:.3f},{hi_r:.3f}] "
              f"AUPRC={auprc:.4f}[{lo_p:.3f},{hi_p:.3f}] (triv {trivial:.4f})  sens@0.5={recall:.3f}")

    with open(run_dir / "test_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "metric", "value", "ci_low", "ci_high", "n_bootstrap", "threshold"])
        w.writerows(results_rows)
    print(f"wrote {run_dir/'test_results.csv'}")

    tcols = target_columns(targets)
    pred_df = pd.DataFrame({
        "source_dataset": test_df[source_column],
        "eid": test_df["eid"].astype(str),
        "image_id": test_df["image_id"].astype(str),
        "image_path": test_df[path_column],
    })
    for i, t in enumerate(targets):
        pred_df[tcols[i]] = test_df[tcols[i]]
        pred_df[f"pred_{t}"] = probs[:, i]
    pred_df.to_csv(run_dir / "predictions.csv", index=False)
    print(f"wrote {run_dir/'predictions.csv'}")

    _plot_grid(run_dir / "per_target_pr_curves.png", targets, labels, probs, kind="pr")
    _plot_grid(run_dir / "per_target_roc_curves.png", targets, labels, probs, kind="roc")
    print("wrote PR/ROC grids")


def _plot_grid(out_path, targets, labels, probs, kind):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for i, (t, ax) in enumerate(zip(targets, axes.ravel())):
        y = labels[:, i].astype(int)
        p = probs[:, i]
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
        ax.set_title(t); ax.legend(loc="lower left" if kind == "roc" else "upper right")
        ax.grid(alpha=0.3)
    fig.suptitle(f"{'PR' if kind == 'pr' else 'ROC'} curves per target (id_test, final-epoch)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
