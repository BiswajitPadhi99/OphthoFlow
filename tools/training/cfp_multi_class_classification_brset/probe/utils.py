from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def snapshot_config(cfg: dict, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


class EpochCSVLogger:
    def __init__(self, path: Path, header: list[str]):
        self.path = Path(path)
        self.header = header
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(self.header)

    def write(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in self.header])


def _masked_slice(labels_t: np.ndarray, scores_t: np.ndarray):
    m = ~np.isnan(labels_t)
    return labels_t[m], scores_t[m], m


def per_target_metrics(labels: np.ndarray, scores: np.ndarray, label_names: list[str]) -> dict:
    out = {}
    for i, name in enumerate(label_names):
        y, p, _ = _masked_slice(labels[:, i], scores[:, i])
        if len(y) == 0 or len(np.unique(y)) < 2:
            out[name] = {"auroc": None, "auprc": None}
        else:
            out[name] = {
                "auroc": float(roc_auc_score(y, p)),
                "auprc": float(average_precision_score(y, p)),
            }
    return out


def mean_ignore_none(values) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y_true)) < 2:
        return 0.5, float("nan")
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    prec, rec = prec[:-1], rec[:-1]
    denom = prec + rec
    f1 = np.where(denom > 0, 2 * prec * rec / np.maximum(denom, 1e-12), 0.0)
    if len(f1) == 0:
        return 0.5, float("nan")
    best = int(np.argmax(f1))
    return float(thr[best]), float(f1[best])


def sensitivity_at_specificity(y_true: np.ndarray, y_prob: np.ndarray,
                               target_spec: float) -> tuple[float, float, float]:
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    mask = spec >= target_spec
    if not mask.any():
        return float("nan"), float("nan"), float("nan")
    idx = np.where(mask)[0]
    best = idx[int(np.argmax(tpr[idx]))]
    return float(thr[best]), float(spec[best]), float(tpr[best])


def bootstrap_ci(y: np.ndarray, p: np.ndarray, metric_fn,
                 rng: np.random.Generator, n_resamples: int = 1000,
                 ci: float = 0.95) -> tuple[float, float]:
    n = len(y)
    samples = []
    for _ in range(n_resamples):
        sel = rng.integers(0, n, size=n)
        try:
            val = metric_fn(y[sel], p[sel])
            if np.isfinite(val):
                samples.append(val)
        except ValueError:
            continue
    if not samples:
        return float("nan"), float("nan")
    alpha = (1 - ci) / 2
    return float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha))


def confusion_at_threshold(y: np.ndarray, p: np.ndarray, thr: float = 0.5):
    pred = (p >= thr).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    recall = float(recall_score(y, pred, zero_division=0))
    specificity = float(recall_score(y, pred, pos_label=0, zero_division=0))
    precision = float(precision_score(y, pred, zero_division=0))
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return int(tn), int(fp), int(fn), int(tp), recall, specificity, precision, float(f1)


def _read_results(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            out[(row["target"], row["metric"])] = row
    return out


def write_readme(project_root: Path, run_name: str, labels: list[str],
                 data_root: str, counts: dict, caveats: list[str]) -> None:
    results_root = project_root / "results"
    res = _read_results(results_root / run_name / "test_results.csv")

    def cell(target, metric):
        r = res.get((target, metric))
        if not r or r["value"] in ("", "nan"):
            return "n/a"
        v = r["value"]
        if r.get("ci_low") and r["ci_low"] not in ("", "nan"):
            return f"{float(v):.3f} [{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]"
        return f"{float(v):.3f}"

    def plain(target, metric):
        r = res.get((target, metric))
        return f"{float(r['value']):.3f}" if r and r["value"] not in ("", "nan") else "n/a"

    def triv(target):
        r = res.get((target, "trivial_auprc"))
        return f"{float(r['value']):.4f}" if r else "?"

    lines = []
    lines.append("# BRSET CFP Multi-Label Classification — RETFound MLP Probe\n")
    lines.append(
        "Multi-label binary classification of 11 retinal disease labels plus a derived "
        "`normal` label (12 total) from BRSET color fundus photographs, using a frozen "
        "RETFound MAE (natureCFP, ViT-L) backbone + MLP head with masked BCE.\n")

    lines.append("## Task & data")
    lines.append(f"- Data root: `{data_root}`")
    lines.append(f"- N train / val / test: {counts['train']} / {counts['val']} / {counts['test']}")
    lines.append("- Labels (12) and per-label train positive rate (= trivial AUPRC):")
    for t in labels:
        lines.append(f"  - {t}: {counts['trivial'][t]:.4f}")
    lines.append("")

    lines.append("## Model")
    lines.append("- Backbone: RETFound MAE natureCFP (ViT-L), **frozen**.")
    lines.append("- Pool: `cls_patch` (CLS + mean-patch concat) → 2048-d.")
    lines.append("- Head: Linear(2048→512) → GELU → Dropout(0.1) → Linear(512→12).\n")

    lines.append("## Training")
    lines.append("- Single diagnostic run, seed=42, 30 epochs, cosine + 1-epoch warmup.")
    lines.append("- Masked BCE with per-label pos_weight (from class_weights.json).")
    lines.append("- AdamW lr=1e-3 wd=1e-4, batch 512, fp16 autocast (backbone), fp32 head.")
    lines.append("- Model selection: **best mean-val-AUPRC** checkpoint (`ckpt_best.pth`).\n")

    lines.append("## Threshold optimization")
    lines.append("- Per-label decision threshold is tuned to **maximize F1 on the val set**, then "
                 "applied to id_test (`thresholds.json`).")
    lines.append("- The test results report per-label P/R/F1/confusion at BOTH the val-tuned "
                 "threshold and the fixed 0.5 threshold. AUROC/AUPRC are threshold-free.\n")

    lines.append("## Results — primary (per-label, best-val model)")
    lines.append("AUROC and AUPRC with 95% bootstrap CIs (1000 resamples). F1 columns at val-tuned threshold.\n")
    lines.append("| Label | trivial AUPRC | AUROC | AUPRC | F1@val-thr | F1@0.5 |")
    lines.append("|---|---|---|---|---|---|")
    for t in labels:
        lines.append(f"| {t} | {triv(t)} | {cell(t, 'auroc')} | {cell(t, 'auprc')} "
                     f"| {plain(t, 'f1_at_valthr')} | {plain(t, 'f1_at_0.5')} |")
    lines.append("")

    lines.append("## Macro means")
    for metric, name in [("auroc", "AUROC"), ("auprc", "AUPRC"),
                         ("f1_at_valthr", "F1@val-thr"), ("f1_at_0.5", "F1@0.5")]:
        r = res.get(("MACRO", metric))
        if r and r["value"] not in ("", "nan"):
            lines.append(f"- macro {name}: {float(r['value']):.4f}")
    lines.append("")

    lines.append("## Caveats")
    for c in caveats:
        lines.append(f"- {c}")
    lines.append("")

    lines.append("## Diagnostic-mode disclaimer")
    lines.append(
        "Frozen-backbone probe baseline (no unfreezing, no augmentation tuning beyond the light "
        "RETFound linprobe set). Per-label thresholds are tuned on val only; AUROC/AUPRC are "
        "threshold-free and are the primary signal. Improving any label requires a separate "
        "experiment.\n")

    lines.append("## How to rerun")
    lines.append("```bash")
    lines.append("sbatch scripts/slurm_train.sh")
    lines.append("```")

    (project_root / "README.md").write_text("\n".join(lines) + "\n")
