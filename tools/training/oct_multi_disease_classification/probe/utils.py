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


def per_target_metrics(labels: np.ndarray, scores: np.ndarray, target_names: list[str]) -> dict:
    out = {}
    for i, name in enumerate(target_names):
        y, p = labels[:, i], scores[:, i]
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


def confusion_at_threshold(y: np.ndarray, p: np.ndarray, thr: float = 0.5):
    pred = (p >= thr).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    recall = float(recall_score(y, pred, zero_division=0))
    specificity = float(recall_score(y, pred, pos_label=0, zero_division=0))
    precision = float(precision_score(y, pred, zero_division=0))
    return int(tn), int(fp), int(fn), int(tp), recall, specificity, precision


def bootstrap_ci(y: np.ndarray, p: np.ndarray, metric_fn, rng: np.random.Generator,
                 n_resamples: int = 1000, ci: float = 0.95) -> tuple[float, float]:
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
    lo = float(np.percentile(samples, 100 * (1 - ci) / 2))
    hi = float(np.percentile(samples, 100 * (1 + ci) / 2))
    return lo, hi
