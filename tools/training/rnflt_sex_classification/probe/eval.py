from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import RNFLTDataset, check_source_dataset
from probe.model import build_resnet50
from probe.utils import bootstrap_ci, sweep_f1_threshold


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, cfg, model, device, label_long):
    ds = RNFLTDataset(csv_path, cfg["path_column"], cfg["label_column"],
                      img_size=cfg["img_size"], augment=False, label_long=label_long)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = model(x)
        out = out if cfg["task_type"] == "multiclass" else out.squeeze(1)
        outs.append(out.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(outs), np.concatenate(ys)


def specificity_score(y_true, y_pred):
    return float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))


def write_results(run_dir, rows):
    with open(run_dir / "test_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap", "note"])
        for r in rows:
            w.writerow(r)
    print(f"wrote {run_dir/'test_results.csv'}")


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    tt = cfg["task_type"]
    nb = args.n_bootstrap
    check_source_dataset(cfg["test_csv"], cfg["source_column"], cfg["expected_source_names"])

    device = torch.device("cuda:0")
    model = build_resnet50(cfg["in_channels"], cfg["num_classes"], cfg["imagenet_weights"]).to(device)
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"loaded best.pt epoch={ckpt['epoch']} metrics={ckpt['metrics']}")

    label_long = (tt == "multiclass")
    test_df = pd.read_csv(cfg["test_csv"])
    test_out, test_y = score_csv(cfg["test_csv"], cfg, model, device, label_long)
    rng = np.random.default_rng(cfg["seed"])
    n = len(test_y)

    if tt == "binary":
        val_out, val_y = score_csv(cfg["val_csv"], cfg, model, device, label_long)
        val_p = 1 / (1 + np.exp(-val_out))
        thr, _ = sweep_f1_threshold(val_y, val_p)
        p = 1 / (1 + np.exp(-test_out))
        pred = (p >= thr).astype(int)
        auroc = float(roc_auc_score(test_y, p)); auprc = float(average_precision_score(test_y, p))
        triv = float(test_y.mean())
        au_ci = bootstrap_ci(lambda i: roc_auc_score(test_y[i], p[i]), n, rng, nb)
        ap_ci = bootstrap_ci(lambda i: average_precision_score(test_y[i], p[i]), n, rng, nb)
        f1 = float(f1_score(test_y, pred, zero_division=0))
        pr = float(precision_score(test_y, pred, zero_division=0))
        rc = float(recall_score(test_y, pred, zero_division=0))
        sp = specificity_score(test_y, pred)
        f1c = bootstrap_ci(lambda i: f1_score(test_y[i], pred[i], zero_division=0), n, rng, nb)
        prc = bootstrap_ci(lambda i: precision_score(test_y[i], pred[i], zero_division=0), n, rng, nb)
        rcc = bootstrap_ci(lambda i: recall_score(test_y[i], pred[i], zero_division=0), n, rng, nb)
        spc = bootstrap_ci(lambda i: specificity_score(test_y[i], pred[i]), n, rng, nb)
        tn, fp, fn, tp = confusion_matrix(test_y, pred, labels=[0, 1]).ravel()
        print(f"AUROC={auroc:.4f} AUPRC={auprc:.4f} (triv {triv:.3f}) | @thr={thr:.3f} "
              f"F1={f1:.4f} P={pr:.4f} R={rc:.4f} Spec={sp:.4f} | CM TN={tn} FP={fp} FN={fn} TP={tp}")
        write_results(run_dir, [
            ["auroc", f"{auroc:.6f}", f"{au_ci[0]:.6f}", f"{au_ci[1]:.6f}", nb, ""],
            ["auprc", f"{auprc:.6f}", f"{ap_ci[0]:.6f}", f"{ap_ci[1]:.6f}", nb, f"trivial={triv:.4f}"],
            ["f1", f"{f1:.6f}", f"{f1c[0]:.6f}", f"{f1c[1]:.6f}", nb, f"thr={thr:.4f}"],
            ["precision", f"{pr:.6f}", f"{prc[0]:.6f}", f"{prc[1]:.6f}", nb, f"thr={thr:.4f}"],
            ["recall", f"{rc:.6f}", f"{rcc[0]:.6f}", f"{rcc[1]:.6f}", nb, f"thr={thr:.4f}"],
            ["specificity", f"{sp:.6f}", f"{spc[0]:.6f}", f"{spc[1]:.6f}", nb, f"thr={thr:.4f}"],
        ])
        with open(run_dir / "confusion_matrix.csv", "w", newline="") as f:
            f.write(f"# confusion matrix at val-tuned F1 threshold = {thr:.4f}\n")
            w = csv.writer(f); w.writerow(["", "pred_neg", "pred_pos"])
            w.writerow(["actual_neg", tn, fp]); w.writerow(["actual_pos", fn, tp])
        pd.DataFrame({"source_dataset": test_df[cfg["source_column"]], "eid": test_df["eid"],
                      "image_path": test_df[cfg["path_column"]], "label": test_y.astype(int),
                      "prob": p}).to_csv(run_dir / "predictions.csv", index=False)

    elif tt == "multiclass":
        e = np.exp(test_out - test_out.max(axis=1, keepdims=True))
        prob = e / e.sum(axis=1, keepdims=True)
        pred = prob.argmax(axis=1)
        C = cfg["num_classes"]
        acc = float(accuracy_score(test_y, pred))
        mf1 = float(f1_score(test_y, pred, average="macro"))
        mau = float(roc_auc_score(test_y, prob, multi_class="ovr", average="macro"))
        acc_ci = bootstrap_ci(lambda i: accuracy_score(test_y[i], pred[i]), n, rng, nb)
        mf1_ci = bootstrap_ci(lambda i: f1_score(test_y[i], pred[i], average="macro"), n, rng, nb)

        def mau_fn(i):
            try:
                return roc_auc_score(test_y[i], prob[i], multi_class="ovr", average="macro")
            except ValueError:
                return np.nan
        mau_ci = bootstrap_ci(mau_fn, n, rng, nb)
        per_class_f1 = f1_score(test_y, pred, average=None, labels=list(range(C)))
        cm = confusion_matrix(test_y, pred, labels=list(range(C)))
        print(f"acc={acc:.4f} macroF1={mf1:.4f} macroAUROC={mau:.4f} | per-class F1={np.round(per_class_f1,4)}")
        rows = [
            ["accuracy", f"{acc:.6f}", f"{acc_ci[0]:.6f}", f"{acc_ci[1]:.6f}", nb, ""],
            ["macro_f1", f"{mf1:.6f}", f"{mf1_ci[0]:.6f}", f"{mf1_ci[1]:.6f}", nb, ""],
            ["macro_auroc", f"{mau:.6f}", f"{mau_ci[0]:.6f}", f"{mau_ci[1]:.6f}", nb, "OvR"],
        ]
        for c in range(C):
            rows.append([f"f1_class_{c}", f"{per_class_f1[c]:.6f}", "", "", "", ""])
        write_results(run_dir, rows)
        with open(run_dir / "confusion_matrix.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([""] + [f"pred_{c}" for c in range(C)])
            for c in range(C):
                w.writerow([f"actual_{c}"] + list(cm[c]))
        out = {"source_dataset": test_df[cfg["source_column"]], "eid": test_df["eid"],
               "image_path": test_df[cfg["path_column"]], "label": test_y.astype(int), "pred": pred}
        for c in range(C):
            out[f"prob_{c}"] = prob[:, c]
        pd.DataFrame(out).to_csv(run_dir / "predictions.csv", index=False)

    else:
        tmean = float(cfg["target_mean"]); tstd = float(cfg["target_std"])
        pred = test_out * tstd + tmean
        y = test_y.astype(float)
        err = pred - y
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        pearson = float(np.corrcoef(y, pred)[0, 1])
        triv_mae = float(np.mean(np.abs(y - tmean)))
        mae_ci = bootstrap_ci(lambda i: np.mean(np.abs(pred[i] - y[i])), n, rng, nb)
        rmse_ci = bootstrap_ci(lambda i: np.sqrt(np.mean((pred[i] - y[i]) ** 2)), n, rng, nb)
        r2_ci = bootstrap_ci(lambda i: 1 - np.sum((pred[i]-y[i])**2)/np.sum((y[i]-y[i].mean())**2), n, rng, nb)
        pr_ci = bootstrap_ci(lambda i: np.corrcoef(y[i], pred[i])[0, 1], n, rng, nb)
        print(f"MAE={mae:.3f} (trivial {triv_mae:.3f}) RMSE={rmse:.3f} R2={r2:.4f} Pearson={pearson:.4f}")
        write_results(run_dir, [
            ["mae", f"{mae:.6f}", f"{mae_ci[0]:.6f}", f"{mae_ci[1]:.6f}", nb, f"trivial={triv_mae:.4f}"],
            ["rmse", f"{rmse:.6f}", f"{rmse_ci[0]:.6f}", f"{rmse_ci[1]:.6f}", nb, ""],
            ["r2", f"{r2:.6f}", f"{r2_ci[0]:.6f}", f"{r2_ci[1]:.6f}", nb, ""],
            ["pearson_r", f"{pearson:.6f}", f"{pr_ci[0]:.6f}", f"{pr_ci[1]:.6f}", nb, ""],
        ])
        pd.DataFrame({"source_dataset": test_df[cfg["source_column"]], "eid": test_df["eid"],
                      "image_path": test_df[cfg["path_column"]], "true_age": y,
                      "pred_age": pred}).to_csv(run_dir / "predictions.csv", index=False)

    print(f"wrote {run_dir/'predictions.csv'}")


if __name__ == "__main__":
    main()
