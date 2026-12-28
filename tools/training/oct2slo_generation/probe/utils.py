#!/usr/bin/env python
import csv
import math
import os

import numpy as np

DISEASES = ["AMD", "DR", "Glaucoma"]
METRICS = ["l1", "l2", "psnr", "ssim", "lpips"]


def disease_of(fname):
    return os.path.basename(fname).split("_")[1]


def _l1(p, t):
    return float(np.abs(p - t).mean())


def _l2(p, t):
    return float(((p - t) ** 2).mean())


def _psnr(p, t):
    mse = ((p - t) ** 2).mean()
    if mse <= 0:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _ssim(p, t):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(p, t, channel_axis=-1, data_range=1.0))


def to_lpips_tensor(img01, device):
    import torch
    t = torch.from_numpy(img01.transpose(2, 0, 1)).float().unsqueeze(0)
    return (t * 2.0 - 1.0).to(device)


def sample_metrics(pred01, target01, lpips_model=None, device="cpu"):
    out = {"l1": _l1(pred01, target01), "l2": _l2(pred01, target01),
           "psnr": _psnr(pred01, target01), "ssim": _ssim(pred01, target01)}
    if lpips_model is not None:
        import torch
        with torch.no_grad():
            d = lpips_model(to_lpips_tensor(pred01, device), to_lpips_tensor(target01, device))
        out["lpips"] = float(d.flatten()[0].item())
    else:
        out["lpips"] = float("nan")
    return out


def bootstrap_ci(values, n_boot=1000, seed=0, alpha=0.05):
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(v)
    means = v[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def write_results_csv(path, arrays, n_boot=1000, seed=0):
    n = len(next(iter(arrays.values())))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap", "n_samples"])
        for m in METRICS:
            mean, lo, hi = bootstrap_ci(arrays[m], n_boot=n_boot, seed=seed)
            w.writerow([m, f"{mean:.6f}", f"{lo:.6f}", f"{hi:.6f}", n_boot, n])


def write_per_disease_csv(path, arrays, diseases):
    diseases = np.asarray(diseases)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["disease", "n"] + METRICS)
        for d in DISEASES + ["ALL"]:
            mask = np.ones(len(diseases), bool) if d == "ALL" else (diseases == d)
            if mask.sum() == 0:
                continue
            row = [d, int(mask.sum())]
            for m in METRICS:
                row.append(f"{np.asarray(arrays[m])[mask].mean():.6f}")
            w.writerow(row)


def make_grid(triples, path, pad=4):
    from PIL import Image
    rows = []
    for inp, tgt, pred in triples:
        cells = [np.clip(x, 0, 1) for x in (inp, tgt, pred)]
        sep = np.ones((cells[0].shape[0], pad, 3))
        rows.append(np.concatenate([cells[0], sep, cells[1], sep, cells[2]], axis=1))
    hsep = np.ones((pad, rows[0].shape[1], 3))
    stacked = rows[0]
    for r in rows[1:]:
        stacked = np.concatenate([stacked, hsep, r], axis=0)
    Image.fromarray((stacked * 255).round().astype(np.uint8)).save(path)
    return path
