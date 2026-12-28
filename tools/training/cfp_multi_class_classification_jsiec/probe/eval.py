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
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CFPDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci, macro_auroc_ovr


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
def score_csv(csv_path: str, label_column: str, path_column: str,
              backbone, head, pool: str, img_size: int, device,
              batch_size: int, num_workers: int, amp: bool) -> tuple[np.ndarray, np.ndarray]:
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
    class_names = cfg.get("class_labels", [str(c) for c in labels])
    nb = args.n_bootstrap

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"], num_classes=num_classes).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  val_macro_auroc={ckpt['val_macro_auroc']:.4f}")

    t0 = time.time()
    test_logits, test_labels = score_csv(cfg["test_csv"], label_column, path_column,
                                         backbone, head, cfg["pool"], cfg["img_size"],
                                         device, cfg["batch_size"], cfg["num_workers"], cfg["amp"])
    test_probs = softmax_np(test_logits)
    test_pred = test_logits.argmax(axis=1)
    print(f"test: scored {len(test_labels)} rows in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(cfg["seed"])
    n = len(test_labels)

    macro_auroc = macro_auroc_ovr(test_labels, test_probs, num_classes)
    macro_f1 = float(f1_score(test_labels, test_pred, average="macro", labels=labels, zero_division=0))
    micro_f1 = float(f1_score(test_labels, test_pred, average="micro", labels=labels, zero_division=0))
    qwk = float(cohen_kappa_score(test_labels, test_pred, weights="quadratic", labels=labels))

    macro_auroc_ci = bootstrap_ci(_safe(lambda i: macro_auroc_ovr(test_labels[i], test_probs[i], num_classes)),
                                  n, rng, nb)
    macro_f1_ci = bootstrap_ci(_safe(lambda i: f1_score(test_labels[i], test_pred[i],
                               average="macro", labels=labels, zero_division=0)), n, rng, nb)
    micro_f1_ci = bootstrap_ci(_safe(lambda i: f1_score(test_labels[i], test_pred[i],
                               average="micro", labels=labels, zero_division=0)), n, rng, nb)
    qwk_ci = bootstrap_ci(_safe(lambda i: cohen_kappa_score(test_labels[i], test_pred[i],
                          weights="quadratic", labels=labels)), n, rng, nb)
    print(f"test {num_classes}-class: macroAUROC={macro_auroc:.4f} [{macro_auroc_ci[0]:.4f},{macro_auroc_ci[1]:.4f}]  "
          f"macroF1={macro_f1:.4f}  microF1/acc={micro_f1:.4f}  QWK(secondary)={qwk:.4f}")
    print("  trivial baseline: random macro-AUROC ~ 0.500")

    prec_c = precision_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    rec_c = recall_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    f1_c = f1_score(test_labels, test_pred, labels=labels, average=None, zero_division=0)
    support_c = np.bincount(test_labels, minlength=num_classes)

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

        W("macro_auroc_ovr", macro_auroc, macro_auroc_ci, nb)
        W("macro_f1", macro_f1, macro_f1_ci, nb)
        W("micro_f1", micro_f1, micro_f1_ci, nb)
        W("qwk_secondary", qwk, qwk_ci, nb)
        for c in labels:
            cname = class_names[c] if c < len(class_names) else str(c)
            W(f"precision_class_{c}", float(prec_c[c]), cls=cname, support=int(support_c[c]))
            W(f"recall_class_{c}", float(rec_c[c]), cls=cname, support=int(support_c[c]))
            W(f"f1_class_{c}", float(f1_c[c]), cls=cname, support=int(support_c[c]))
            W(f"support_class_{c}", float(support_c[c]), cls=cname, support=int(support_c[c]))
    print(f"wrote {res_path}")

    cm_path = run_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        f.write(f"# {num_classes}x{num_classes} confusion matrix on test (rows=true, cols=predicted)\n")
        for c in labels:
            cname = class_names[c] if c < len(class_names) else str(c)
            f.write(f"# class {c} = {cname}\n")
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

    test_df = pd.read_csv(cfg["test_csv"]).reset_index(drop=True)
    if len(test_df) != n:
        raise SystemExit(f"row count mismatch: test CSV={len(test_df)} vs scored={n}")
    if not np.array_equal(test_df[label_column].to_numpy(), test_labels.astype(int)):
        raise SystemExit("row order mismatch: scored labels != test CSV labels")
    pred_path = run_dir / "predictions.csv"
    pred_confidence = test_probs.max(axis=1)
    pred_label_names = [class_names[i] if i < len(class_names) else str(i) for i in test_pred]
    out = {
        "image_id": test_df["image_id"].astype(str),
        "image_path": test_df[path_column],
        "label": test_labels.astype(int),
        "predicted_label": test_pred.astype(int),
        "pred_idx": test_pred.astype(int),
        "pred_label": pred_label_names,
        "confidence": pred_confidence,
    }
    for c in labels:
        out[f"prob_class_{c}"] = test_probs[:, c]
    pd.DataFrame(out).to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")

    write_readme(run_dir, cfg, num_classes, class_names, n, ckpt,
                 macro_auroc, macro_auroc_ci, macro_f1, macro_f1_ci,
                 micro_f1, micro_f1_ci, qwk, qwk_ci,
                 prec_c, rec_c, f1_c, support_c)


def write_readme(run_dir, cfg, num_classes, class_names, n, ckpt,
                 macro_auroc, macro_auroc_ci, macro_f1, macro_f1_ci,
                 micro_f1, micro_f1_ci, qwk, qwk_ci,
                 prec_c, rec_c, f1_c, support_c):
    readme = run_dir.parent.parent / "README.md"
    lines = []
    lines.append("# CFP Multi-Class Classification (JSIEC, 39-class) — RETFound MLP Probe\n")
    lines.append("## Summary\n")
    lines.append(
        f"MLP probe on a frozen RETFound-CFP ViT-L backbone predicting the JSIEC "
        f"39-class fundus diagnosis. Best-val checkpoint selected by **macro-AUROC** "
        f"(one-vs-rest). On id_test (n={n}): macro-AUROC = {macro_auroc:.3f} "
        f"(95% CI {macro_auroc_ci[0]:.3f}-{macro_auroc_ci[1]:.3f}); macro-F1 = "
        f"{macro_f1:.3f} (95% CI {macro_f1_ci[0]:.3f}-{macro_f1_ci[1]:.3f}); "
        f"accuracy (micro-F1) = {micro_f1:.3f} (95% CI {micro_f1_ci[0]:.3f}-{micro_f1_ci[1]:.3f}). "
        f"QWK (secondary, NOT an ordinal task) = {qwk:.3f}. "
        f"Best epoch = {ckpt['epoch']} (val macro-AUROC {ckpt['val_macro_auroc']:.3f}). "
        f"See test_results.csv for per-class metrics and confusion_matrix.csv for the 39x39 matrix.\n")
    lines.append("## Task & Data\n")
    lines.append("- Source: JSIEC (1000 CFP, 39 folder-encoded classes), shipped 3-way split.\n")
    lines.append(f"- CSVs: {cfg['train_csv']} (+ val.csv, id_test.csv).\n")
    lines.append("- Schema: image_id, image_path (absolute), label (name), label_idx (0-38 integer target).\n")
    lines.append("- Per-image evaluation. NO field filter (JSIEC has no field column).\n")
    lines.append("- Class imbalance: extreme; train counts 4 (bietti_crystalline_dystrophy) to 63 "
                 "(blurred_fundus_no_pdr). class_weights.json inverse-frequency weights used in CE.\n")
    lines.append("## Model\n")
    lines.append("- Backbone: RETFound MAE natureCFP (ViT-Large), FROZEN.\n")
    lines.append("- Pool: cls_patch (CLS + mean patch tokens, concat) -> 2048-dim.\n")
    lines.append(f"- Head: Linear(2048->512) -> GELU -> Dropout(0.1) -> Linear(512->{num_classes}).\n")
    lines.append("## Training\n")
    lines.append("- AdamW lr=1e-3 wd=1e-4; cosine + 1-epoch warmup; batch 512; fp16 autocast; 30 epochs; seed 42.\n")
    lines.append("- Loss: CrossEntropy weighted by class_weights.json (inverse-frequency, mapped by label_idx).\n")
    lines.append("- Best checkpoint by val macro-AUROC (one-vs-rest).\n")
    lines.append("## Per-class test metrics\n")
    lines.append("| idx | class | precision | recall | f1 | support |")
    lines.append("|---|---|---|---|---|---|")
    for c in range(num_classes):
        cname = class_names[c] if c < len(class_names) else str(c)
        lines.append(f"| {c} | {cname} | {prec_c[c]:.3f} | {rec_c[c]:.3f} | {f1_c[c]:.3f} | {int(support_c[c])} |")
    lines.append("")
    lines.append("## Caveats\n")
    lines.append("1. **Tiny dataset.** 1000 images / 39 classes; several classes have <10 total images and "
                 "id_test per-class support as low as 3.\n")
    lines.append("2. **Not ordinal.** Classes are distinct diagnoses; QWK is reported only for cross-task "
                 "continuity. macro-AUROC and macro-F1 are the right metrics.\n")
    lines.append("3. **Quality/non-disease classes** (blurred_fundus_no_pdr, blurred_fundus_suspected_pdr, "
                 "silicone_oil_in_eye) are not clean disease labels; exclude for cross-dataset disease comparison.\n")
    lines.append("4. **Backbone frozen.** Fully fine-tuned JSIEC models score higher.\n")
    lines.append("## Run commands\n")
    lines.append("```\nsbatch scripts/slurm_train.sh\npython -m probe.eval --run_dir outputs/<run_name>\n```\n")
    lines.append("## Output locations\n")
    lines.append(f"- Per-run: outputs/<run_name>/{{best.pt, last.pt, train_log.csv, config.yaml, "
                 f"test_results.csv, confusion_matrix.csv, predictions.csv}}\n")
    lines.append("- SLURM logs: results/slurm-<job_id>.{out,err}\n")
    with open(readme, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {readme}")


if __name__ == "__main__":
    main()
