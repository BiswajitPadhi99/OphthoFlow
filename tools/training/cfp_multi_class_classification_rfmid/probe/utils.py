from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)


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


def optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    prec, rec = prec[:-1], rec[:-1]
    denom = prec + rec
    f1 = np.where(denom > 0, 2 * prec * rec / denom, 0.0)
    if len(f1) == 0:
        return 0.5, 0.0
    best = int(np.argmax(f1))
    return float(thr[best]), float(f1[best])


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
    f1 = float(f1_score(y, pred, zero_division=0))
    return int(tn), int(fp), int(fn), int(tp), recall, specificity, precision, f1


def _read_results(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            out[(row["target"], row["metric"])] = row
    return out


def write_readme(project_root: Path, run_name: str, targets: list[str],
                 data_root: str, split_counts: dict, trivial: dict,
                 thresholds: dict) -> None:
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
        if not r or r["value"] in ("", "nan"):
            return "n/a"
        return f"{float(r['value']):.3f}"

    lines = []
    lines.append("# RFMiD Multi-Label Disease Classification — RETFound MLP Probe\n")
    lines.append(
        "Multi-label binary classification of 25 retinal-disease labels (24 disease "
        "categories + `normal`) from color fundus photographs (RFMiD) using a **frozen** "
        "RETFound MAE backbone (ViT-L, CFP-pretrained) + a small MLP head, trained with "
        "masked BCE and per-label `pos_weight`.\n")

    lines.append("## Task & data")
    lines.append(f"- Data root: `{data_root}`")
    lines.append(f"- N train / val / test: {split_counts['train']} / {split_counts['val']} / {split_counts['test']}")
    lines.append("- 25 labels (every column after `image_id, image_path`). RFMiD fully labels all "
                 "source columns for every image, so there are no NaN cells in practice; the masked-BCE "
                 "pipeline is retained for schema consistency.")
    lines.append("- Per-label train positive rate (non-NaN denominator), = trivial AUPRC:")
    for t in targets:
        lines.append(f"  - `{t}`: {trivial[t]:.4f}")
    lines.append("")

    lines.append("## Model")
    lines.append("- Backbone: RETFound MAE natureCFP (ViT-L), **frozen** (fp16 autocast, no_grad).")
    lines.append("- Pool: `cls_patch` (CLS + mean-patch concat) → 2048-d.")
    lines.append("- Head: Linear(2048→512) → GELU → Dropout(0.1) → Linear(512→25).\n")

    lines.append("## Training")
    lines.append("- Single diagnostic run (`posweight`): masked BCE with per-label `pos_weight` (= train neg/pos).")
    lines.append("- AdamW lr=1e-3 wd=1e-4, cosine + 1-epoch warmup, batch 512 (fallback 256), 30 epochs, seed=42.")
    lines.append("- Best checkpoint = epoch with the highest **mean val AUPRC** across labels.\n")

    lines.append("## Threshold optimization (VAL-tuned F1)")
    lines.append(
        "Threshold-free metrics (AUROC, AUPRC) need no threshold. For the threshold-dependent "
        "metrics (precision / recall / F1 / confusion), the decision threshold for each label is "
        "chosen to **maximize F1 on the VALIDATION predictions**, then applied unchanged to "
        "`id_test`. Per-label tables report BOTH the val-tuned threshold and the default 0.5. "
        "The tuned thresholds are saved to `results/" + run_name + "/thresholds.json`.\n")

    lines.append("## Results — per-label (id_test, best-val checkpoint)")
    lines.append("AUROC / AUPRC with 95% bootstrap CIs (1000 resamples). F1 at the val-tuned threshold and at 0.5.\n")
    lines.append("| Label | trivial AUPRC | AUROC | AUPRC | F1@tuned | F1@0.5 | tuned thr |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in targets:
        thr = thresholds.get(t)
        thr_s = f"{thr:.3f}" if thr is not None else "n/a"
        lines.append(f"| `{t}` | {trivial[t]:.4f} | {cell(t, 'auroc')} | {cell(t, 'auprc')} "
                     f"| {plain(t, 'f1_at_tuned')} | {plain(t, 'f1_at_0.5')} | {thr_s} |")
    lines.append("")

    lines.append("## Macro means")
    for m, label in [("auroc", "AUROC"), ("auprc", "AUPRC"),
                     ("f1_at_tuned", "F1@tuned"), ("f1_at_0.5", "F1@0.5")]:
        r = res.get(("__macro__", m))
        v = f"{float(r['value']):.4f}" if r and r["value"] not in ("", "nan") else "n/a"
        lines.append(f"- mean {label}: {v}")
    lines.append("")

    lines.append("## Outputs")
    lines.append(f"- `results/{run_name}/test_results.csv` — per-label + macro metrics with CIs.")
    lines.append(f"- `results/{run_name}/thresholds.json` — val-tuned F1-optimal threshold per label.")
    lines.append(f"- `results/{run_name}/predictions.csv` — per label: truth, `pred_<label>` (confidence = raw "
                 "sigmoid prob), `decision_<label>` (binary call at val-tuned threshold).")
    lines.append(f"- `results/{run_name}/per_target_pr_curves.png`, `per_target_roc_curves.png`.")
    lines.append("")

    lines.append("## Diagnostic-mode disclaimer")
    lines.append(
        "Frozen-backbone probe baseline: no early stopping, no expectation band. Sanity checks are "
        "non-blocking (first-epoch low-signal labels emit a WARNING and the run continues). Improving "
        "a label requires a separate experiment (unfreezing, augmentation, reweighting).\n")

    lines.append("## How to rerun")
    lines.append("```bash")
    lines.append("sbatch scripts/slurm_train.sh")
    lines.append("```")

    (project_root / "README.md").write_text("\n".join(lines) + "\n")


def save_json(obj, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
