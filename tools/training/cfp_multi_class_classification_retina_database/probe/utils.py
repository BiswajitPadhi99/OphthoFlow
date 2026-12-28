from __future__ import annotations

import csv
import datetime as _dt
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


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


def mean_ignore_none(values) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def per_label_binary_metrics(labels: np.ndarray, scores: np.ndarray,
                             names: list[str]) -> dict:
    out = {}
    for i, name in enumerate(names):
        m = ~np.isnan(labels[:, i])
        y, p = labels[m, i], scores[m, i]
        if len(y) == 0 or len(np.unique(y)) < 2:
            out[name] = {"auroc": None, "auprc": None}
        else:
            out[name] = {
                "auroc": float(roc_auc_score(y, p)),
                "auprc": float(average_precision_score(y, p)),
            }
    return out


def f1_max_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.5
    cand = np.unique(p)
    best_thr, best_f1 = 0.5, -1.0
    for thr in cand:
        pred = (p >= thr).astype(np.int32)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


def binary_report_at_threshold(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def glaucoma_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray,
                     n_classes: int = 3) -> dict:
    labels = list(range(n_classes))
    out = {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else float("nan"),
    }
    try:
        out["macro_auroc_ovr"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr",
                                                      average="macro", labels=labels))
    except Exception:
        out["macro_auroc_ovr"] = None
    return out


def bootstrap_ci(values_fn, n: int, rng: np.random.Generator, n_resamples: int = 1000,
                 ci: float = 0.95) -> tuple[float, float]:
    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            v = values_fn(idx)
        except Exception:
            v = float("nan")
        samples[i] = v if v is not None else float("nan")
    alpha = (1 - ci) / 2
    return float(np.nanquantile(samples, alpha)), float(np.nanquantile(samples, 1 - alpha))
