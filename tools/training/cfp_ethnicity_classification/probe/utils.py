from __future__ import annotations

import csv
import datetime as _dt
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, recall_score, roc_auc_score)


CLASS_NAMES = ["white", "mixed", "asian", "black", "chinese", "other"]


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
    HEADER = [
        "epoch", "train_loss", "val_loss",
        "val_accuracy", "val_balanced_accuracy", "val_macro_f1", "val_micro_f1",
        "val_auroc_macro_ovr", "val_auprc_macro_ovr",
        "val_recall_white", "val_recall_mixed", "val_recall_asian",
        "val_recall_black", "val_recall_chinese", "val_recall_other",
        "lr", "epoch_time_sec",
        "samples_seen_white", "samples_seen_mixed", "samples_seen_asian",
        "samples_seen_black", "samples_seen_chinese", "samples_seen_other",
    ]

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(self.HEADER)

    def write(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in self.HEADER])


def _one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    oh = np.zeros((y.shape[0], num_classes), dtype=np.int32)
    oh[np.arange(y.shape[0]), y.astype(int)] = 1
    return oh


def compute_metrics_multiclass(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> dict:
    y_pred = y_prob.argmax(axis=1)
    y_oh = _one_hot(y_true, num_classes)
    recall_per_class = recall_score(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "auroc_macro_ovr": float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")),
        "auprc_macro_ovr": float(average_precision_score(y_oh, y_prob, average="macro")),
        "recall_per_class": [float(r) for r in recall_per_class],
    }


def bootstrap_ci(values_fn, n: int, rng: np.random.Generator, n_resamples: int = 1000,
                 ci: float = 0.95) -> tuple[float, float]:
    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            samples[i] = values_fn(idx)
        except Exception:
            samples[i] = np.nan
    valid = samples[~np.isnan(samples)]
    if len(valid) == 0:
        return float("nan"), float("nan")
    alpha = (1 - ci) / 2
    lo = float(np.quantile(valid, alpha))
    hi = float(np.quantile(valid, 1 - alpha))
    return lo, hi
