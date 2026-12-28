from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def compute_sample_weights(targets: np.ndarray) -> np.ndarray:
    n, t_dim = targets.shape
    weights = np.zeros(n, dtype=np.float64)
    for t in range(t_dim):
        col = targets[:, t]
        non_nan = ~np.isnan(col)
        n_pos = int(np.sum(col[non_nan] == 1))
        n_neg = int(np.sum(col[non_nan] == 0))
        inv_pos = 1.0 / n_pos if n_pos > 0 else 0.0
        inv_neg = 1.0 / n_neg if n_neg > 0 else 0.0
        weights[(col == 1)] += inv_pos
        weights[(col == 0)] += inv_neg
    return weights


def build_balanced_sampler(targets: np.ndarray, generator: torch.Generator) -> WeightedRandomSampler:
    weights = compute_sample_weights(targets)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )
