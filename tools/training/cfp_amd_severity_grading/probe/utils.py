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


def compute_class_weights(csv_path: str, label_column: str, field_column: str,
                          field_filter: str, num_classes: int,
                          beta: float = 0.999) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=[label_column, field_column])
    df = df[df[field_column] == field_filter]
    counts = df[label_column].value_counts()
    weights = np.empty(num_classes, dtype=np.float64)
    for c in range(num_classes):
        n_c = int(counts.get(c, 0))
        if n_c == 0:
            raise ValueError(f"class {c} has no F2 examples in {csv_path}")
        weights[c] = (1.0 - beta) / (1.0 - beta ** n_c)
    return weights


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                               num_classes: int = 12) -> dict:
    labels = list(range(num_classes))
    return {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels,
                                   zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
    }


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
