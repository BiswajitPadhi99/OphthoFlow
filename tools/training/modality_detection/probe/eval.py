import argparse

args_prefix = ""
import csv
import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from torch.utils.data import DataLoader

from dataset import ModalityDataset
from model import build_model
from utils import CLASS_NAMES, bootstrap_ci, load_config


@torch.no_grad()
def infer(model, csv_path, cfg, device, subset=None):
    ds = ModalityDataset(csv_path, cfg, train=False)
    n_before = len(ds.df)
    ds.df = ds.df[ds.df[cfg["label_column"]] < cfg["num_classes"]].reset_index(drop=True)
    if len(ds.df) != n_before:
        print(f"  [compat] dropped {n_before - len(ds.df)} rows with target >= "
              f"num_classes={cfg['num_classes']} from {os.path.basename(csv_path)}")
    if subset:
        ds.df = ds.df.groupby(cfg["label_column"], group_keys=False).head(subset).reset_index(drop=True)
    ld = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                    num_workers=cfg["num_workers"], pin_memory=True)
    probs = []
    model.eval()
    for x, _ in ld:
        x = x.to(device, non_blocking=True)
        probs.append(F.softmax(model(x), dim=1).cpu().numpy())
    probs = np.concatenate(probs)
    df = ds.df.reset_index(drop=True)
    y = df[cfg["label_column"]].to_numpy()
    return df, y, probs


def macro_auroc_ovr(y, probs):
    present = sorted(set(int(c) for c in np.unique(y)))
    aucs = []
    for c in present:
        yc = (y == c).astype(int)
        if yc.min() == yc.max():
            continue
        aucs.append(roc_auc_score(yc, probs[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def eval_split(name, df, y, probs, cfg, out_dir):
    names = CLASS_NAMES[:cfg["num_classes"]]
    pred = probs.argmax(1)
    rows = []

    acc, lo, hi = bootstrap_ci(y, pred, lambda a, b: accuracy_score(a, b), seed=cfg["seed"])
    rows.append(["accuracy", "", acc, lo, hi, 1000])
    mf1, lo, hi = bootstrap_ci(y, pred, lambda a, b: f1_score(a, b, average="macro"), seed=cfg["seed"])
    rows.append(["macro_f1", "", mf1, lo, hi, 1000])
    wf1, lo, hi = bootstrap_ci(y, pred, lambda a, b: f1_score(a, b, average="weighted"), seed=cfg["seed"])
    rows.append(["weighted_f1", "", wf1, lo, hi, 1000])
    rows.append(["macro_auroc_ovr", "", macro_auroc_ovr(y, probs), "", "", 1000])

    p, r, f, s = precision_recall_fscore_support(
        y, pred, labels=list(range(cfg["num_classes"])), zero_division=0)
    for c in range(cfg["num_classes"]):
        present = s[c] > 0
        rows.append([f"precision", names[c], p[c] if present else "", "", "", int(s[c])])
        rows.append([f"recall", names[c], r[c] if present else "", "", "", int(s[c])])
        rows.append([f"f1", names[c], f[c] if present else "", "", "", int(s[c])])

    with open(os.path.join(out_dir, f"{args_prefix}{name}_test_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "class", "value", "ci_low", "ci_high", "n_bootstrap_or_support"])
        w.writerows(rows)

    cm = confusion_matrix(y, pred, labels=list(range(cfg["num_classes"])))
    cm_df = pd.DataFrame(cm, index=[f"true_{n}" for n in names],
                         columns=[f"pred_{n}" for n in names])
    cm_df.to_csv(os.path.join(out_dir, f"{args_prefix}{name}_confusion_matrix.csv"))

    pr = df.copy()
    pr["label"] = y
    pr["pred"] = pred
    for c in range(cfg["num_classes"]):
        pr[f"prob_{names[c].lower()}"] = probs[:, c]
    keep = [cfg["source_column"], "modality", "eid", "image_id", cfg["path_column"],
            "label", "pred"] + [f"prob_{n.lower()}" for n in names]
    pr[[k for k in keep if k in pr.columns]].to_csv(
        os.path.join(out_dir, f"{args_prefix}{name}_predictions.csv"), index=False)

    print(f"[{name}] acc={acc:.4f} macroF1={mf1:.4f} "
          f"weightedF1={wf1:.4f} macroAUROC(OVR)={macro_auroc_ovr(y, probs):.4f}")
    return {"acc": acc, "macro_f1": mf1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--subset", type=int, default=None, help="cap rows per class (dry run)")
    ap.add_argument("--ckpt", default="best.pt", help="checkpoint filename inside run_dir")
    ap.add_argument("--prefix", default="", help="prefix for output files, to avoid clobbering")
    args = ap.parse_args()
    cfg = load_config(os.path.join(args.run_dir, "config.yaml"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(cfg).to(device)
    global args_prefix
    args_prefix = args.prefix
    ckpt = os.path.join(args.run_dir, args.ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    print(f"[eval] loaded {ckpt}")

    res = {}
    for name, key in [("id", "id_test_csv"), ("ood", "ood_test_csv")]:
        df, y, probs = infer(model, cfg[key], cfg, device, subset=args.subset)
        res[name] = eval_split(name, df, y, probs, cfg, args.run_dir)

        if name == "ood":
            pred = probs.argmax(1)
            by = []
            for src, g in df.assign(_correct=(pred == y)).groupby(cfg["source_column"]):
                by.append([src, len(g), float(g["_correct"].mean())])
            pd.DataFrame(by, columns=["source_dataset", "n", "accuracy"]).to_csv(
                os.path.join(args.run_dir, f"{args.prefix}ood_by_source.csv"), index=False)
            print("[ood_by_source]")
            for src, n, a in by:
                print(f"    {src:28s} n={n:4d} acc={a:.4f}")

    gap_acc = res["id"]["acc"] - res["ood"]["acc"]
    gap_f1 = res["id"]["macro_f1"] - res["ood"]["macro_f1"]
    print(f"\n[gap] id->ood  acc {res['id']['acc']:.4f}->{res['ood']['acc']:.4f} "
          f"(gap {gap_acc:.4f}) | macroF1 {res['id']['macro_f1']:.4f}->{res['ood']['macro_f1']:.4f} "
          f"(gap {gap_f1:.4f})")


if __name__ == "__main__":
    main()
