from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score, roc_curve)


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


def per_target_metrics(labels: np.ndarray, scores: np.ndarray, target_names: list[str]) -> dict:
    out = {}
    for i, name in enumerate(target_names):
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


def stratified_bootstrap_ci(y: np.ndarray, p: np.ndarray, sources: np.ndarray,
                            metric_fn, rng: np.random.Generator,
                            n_resamples: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    src_idx = {s: np.where(sources == s)[0] for s in np.unique(sources)}
    samples = []
    for _ in range(n_resamples):
        parts = [rng.choice(idx, size=len(idx), replace=True) for idx in src_idx.values()]
        sel = np.concatenate(parts)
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
    return int(tn), int(fp), int(fn), int(tp), recall, specificity, precision


def _read_results(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            out[(row["target"], row["metric"])] = row
    return out


def _read_per_source(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            out[(row["source"], row["metric"])] = row
    return out


def write_readme(project_root: Path, run_names: dict, targets: list[str],
                 source_names: list[str], data_root: str,
                 train_counts: dict, caveats: list[str]) -> None:
    results_root = project_root / "results"
    res = {k: _read_results(results_root / rn / "test_results.csv") for k, rn in run_names.items()}

    def cell(run, target, metric):
        r = res[run].get((target, metric))
        if not r or r["value"] in ("", "nan"):
            return "n/a"
        v = r["value"]
        if r.get("ci_low") and r["ci_low"] not in ("", "nan"):
            return f"{float(v):.3f} [{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]"
        return f"{float(v):.3f}"

    def triv(target):
        r = res["posweight"].get((target, "trivial_auprc")) or res["balanced"].get((target, "trivial_auprc"))
        return f"{float(r['value']):.4f}" if r else "?"

    lines = []
    lines.append("# CFP Multi-Disease Classification — RETFound MLP Probe\n")
    lines.append(
        "Multi-label binary classification of 4 retinal diseases (HR, MYA, RVO, ERM) from CFP "
        "using a frozen RETFound MAE backbone + MLP head, trained on a combined dataset "
        "(BRSET + JSIEC + RFMiD + ODIR-5k) with partial labels (masked BCE).\n")

    lines.append("## Task & data")
    lines.append(f"- Data root: `{data_root}`")
    lines.append(f"- N train / val / test: {train_counts['train']} / {train_counts['val']} / {train_counts['test']}")
    lines.append("- Per-target positive rate in train (non-NaN denominator), = trivial AUPRC:")
    for t in targets:
        lines.append(f"  - {t}: {train_counts['trivial'][t]:.4f}")
    lines.append("")

    lines.append("## Model")
    lines.append("- Backbone: RETFound MAE natureCFP (ViT-L), **frozen**.")
    lines.append("- Pool: `cls_patch` (CLS + mean-patch concat) → 2048-d.")
    lines.append("- Head: Linear(2048→512) → GELU → Dropout(0.1) → Linear(512→4).\n")

    lines.append("## Training")
    lines.append("- Two runs, seed=42, exactly 30 epochs (no early stopping), no threshold tuning.")
    lines.append("  - `posweight`: masked BCE with per-target pos_weight; default shuffle.")
    lines.append("  - `balanced`: masked BCE with pos_weight=None; per-target summed-inverse-freq WeightedRandomSampler.")
    lines.append("- AdamW lr=1e-3 wd=1e-4, cosine + 1-epoch warmup, batch 512, fp16 autocast (backbone), fp32 head.\n")

    lines.append("## Results — primary (combined per-target, final-epoch model)")
    lines.append("AUROC and AUPRC with 95% bootstrap CIs (1000 resamples, stratified by source). Threshold 0.5.\n")
    lines.append("| Target | trivial AUPRC | AUROC (pw) | AUROC (bal) | AUPRC (pw) | AUPRC (bal) |")
    lines.append("|---|---|---|---|---|---|")
    for t in targets:
        lines.append(f"| {t} | {triv(t)} | {cell('posweight', t, 'auroc')} | {cell('balanced', t, 'auroc')} "
                     f"| {cell('posweight', t, 'auprc')} | {cell('balanced', t, 'auprc')} |")
    lines.append("")

    lines.append("## Results — per-source marginals (mean over labeled targets)")
    ps = {k: _read_per_source(results_root / rn / "test_results_per_source.csv") for k, rn in run_names.items()}

    def pscell(run, src, metric):
        r = ps[run].get((src, metric))
        return f"{float(r['value']):.3f}" if r and r["value"] not in ("", "nan") else "n/a"

    lines.append("| Source | mean AUROC (pw) | mean AUROC (bal) | mean AUPRC (pw) | mean AUPRC (bal) |")
    lines.append("|---|---|---|---|---|")
    for s in source_names:
        lines.append(f"| {s} | {pscell('posweight', s, 'mean_auroc')} | {pscell('balanced', s, 'mean_auroc')} "
                     f"| {pscell('posweight', s, 'mean_auprc')} | {pscell('balanced', s, 'mean_auprc')} |")
    lines.append("")

    lines.append("## Comparison: posweight vs balanced (per-target AUPRC delta = balanced − posweight)")
    for t in targets:
        pw = res["posweight"].get((t, "auprc"))
        bal = res["balanced"].get((t, "auprc"))
        if pw and bal and pw["value"] not in ("", "nan") and bal["value"] not in ("", "nan"):
            d = float(bal["value"]) - float(pw["value"])
            lines.append(f"- {t}: Δ={d:+.4f} ({'balanced' if d > 0 else 'posweight'} wins)")
    lines.append("")

    lines.append("## Caveats")
    for c in caveats:
        lines.append(f"- {c}")
    lines.append("")

    lines.append("## Diagnostic-mode disclaimer")
    lines.append(
        "This is a diagnostic run with no early stopping, no threshold tuning, no expectation band. "
        "Results establish the frozen-backbone probe baseline. Improving any target requires a separate "
        "experiment (unfreezing, target-specific augmentation, source-reweighting, etc.).\n")

    lines.append("## How to rerun")
    lines.append("```bash")
    lines.append("sbatch scripts/slurm_train_posweight.sh && sbatch scripts/slurm_train_balanced.sh")
    lines.append("```")

    (project_root / "README.md").write_text("\n".join(lines) + "\n")
