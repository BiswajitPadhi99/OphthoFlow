from __future__ import annotations

import csv
import datetime as _dt
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import cohen_kappa_score, f1_score, roc_curve


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_run_name(pool: str, tag: str, now: _dt.datetime | None = None) -> str:
    now = now or _dt.datetime.now()
    return f"{now.strftime('%Y%m%d_%H%M')}_{pool}_{tag}"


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


def compute_class_weights(csv_path: str, label_column: str, num_classes: int) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=[label_column])
    counts = df[label_column].value_counts()
    n_total = len(df)
    weights = np.empty(num_classes, dtype=np.float64)
    for c in range(num_classes):
        n_c = int(counts.get(c, 0))
        if n_c == 0:
            raise ValueError(f"class {c} has no examples in {csv_path}")
        weights[c] = n_total / (num_classes * n_c)
    return weights


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                               num_classes: int = 5) -> dict:
    labels = list(range(num_classes))
    return {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels,
                                   zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
    }


def per_source_qwk(y_true: np.ndarray, y_pred: np.ndarray, sources: np.ndarray,
                   source_names: list[str], num_classes: int = 5) -> dict[str, float | None]:
    labels = list(range(num_classes))
    out: dict[str, float | None] = {}
    for src in source_names:
        mask = sources == src
        if mask.sum() == 0:
            out[src] = None
        else:
            out[src] = float(cohen_kappa_score(y_true[mask], y_pred[mask],
                                               weights="quadratic", labels=labels))
    return out


def sweep_f1_threshold(y_true: np.ndarray, y_score: np.ndarray,
                       lo: float = 0.01, hi: float = 0.99, step: float = 0.01) -> tuple[float, float]:
    probs = 1.0 / (1.0 + np.exp(-y_score)) if (y_score.min() < 0 or y_score.max() > 1) else y_score
    thresholds = np.arange(lo, hi + step / 2, step)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        pred = (probs >= t).astype(np.int32)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = float(f1), float(t)
    return best_t, best_f1


def sensitivity_at_specificity(y_true: np.ndarray, y_prob: np.ndarray,
                               target_spec: float) -> tuple[float, float, float]:
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    mask = spec >= target_spec
    idx_candidates = np.where(mask)[0]
    best = idx_candidates[int(np.argmax(tpr[idx_candidates]))]
    return float(thr[best]), float(spec[best]), float(tpr[best])


def bootstrap_ci(values_fn, n: int, rng: np.random.Generator, n_resamples: int = 1000,
                 ci: float = 0.95) -> tuple[float, float]:
    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = values_fn(idx)
    alpha = (1 - ci) / 2
    lo = float(np.nanquantile(samples, alpha))
    hi = float(np.nanquantile(samples, 1 - alpha))
    return lo, hi
