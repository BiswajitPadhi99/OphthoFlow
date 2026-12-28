from __future__ import annotations

import csv
import datetime as _dt
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import cohen_kappa_score, f1_score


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


def compute_class_weights(csv_path: str, label_column: str, num_classes: int,
                          scheme: str = "inverse_frequency",
                          beta: float = 0.999) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=[label_column])
    counts = df[label_column].value_counts()
    n = np.array([int(counts.get(c, 0)) for c in range(num_classes)], dtype=np.int64)
    if (n == 0).any():
        raise ValueError(f"class with no examples in {csv_path}: counts={n.tolist()}")
    if scheme == "inverse_frequency":
        weights = n.sum() / (num_classes * n.astype(np.float64))
    elif scheme == "effective_number_beta_0.999":
        weights = (1.0 - beta) / (1.0 - beta ** n.astype(np.float64))
    else:
        raise ValueError(f"unknown class_weight_scheme: {scheme!r}")
    return weights.astype(np.float64)


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                               num_classes: int = 4) -> dict:
    labels = list(range(num_classes))
    return {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels,
                                   zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
    }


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
