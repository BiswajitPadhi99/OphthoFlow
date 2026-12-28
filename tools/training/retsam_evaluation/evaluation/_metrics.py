import numpy as np
from medpy.metric.binary import hd95 as _medpy_hd95
from skimage.morphology import skeletonize


def _b(x):
    return np.asarray(x).astype(bool)


def dsc(pred, gt):
    pred, gt = _b(pred), _b(gt)
    if gt.sum() == 0:
        return np.nan
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    return float(2.0 * inter / denom) if denom > 0 else np.nan


def iou(pred, gt):
    pred, gt = _b(pred), _b(gt)
    if gt.sum() == 0:
        return np.nan
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union > 0 else np.nan


def hd95(pred, gt):
    pred, gt = _b(pred), _b(gt)
    if pred.sum() == 0 or gt.sum() == 0:
        return np.nan
    return float(_medpy_hd95(pred.astype(np.uint8), gt.astype(np.uint8)))


def precision(pred, gt):
    pred, gt = _b(pred), _b(gt)
    if gt.sum() == 0:
        return np.nan
    tp = np.logical_and(pred, gt).sum()
    pp = pred.sum()
    return float(tp / pp) if pp > 0 else 0.0


def recall(pred, gt):
    pred, gt = _b(pred), _b(gt)
    if gt.sum() == 0:
        return np.nan
    tp = np.logical_and(pred, gt).sum()
    return float(tp / gt.sum())


def cldice(pred, gt):
    pred, gt = _b(pred), _b(gt)
    if gt.sum() == 0:
        return np.nan
    if pred.sum() == 0:
        return 0.0
    sp = skeletonize(pred)
    sg = skeletonize(gt)
    sp_sum, sg_sum = sp.sum(), sg.sum()
    if sp_sum == 0 or sg_sum == 0:
        return 0.0
    tprec = np.logical_and(sp, gt).sum() / sp_sum
    tsens = np.logical_and(sg, pred).sum() / sg_sum
    if (tprec + tsens) == 0:
        return 0.0
    return float(2.0 * tprec * tsens / (tprec + tsens))


def bootstrap_ci(values, n=1000, seed=42, ci=95):
    vals = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if vals.size == 0:
        return {"point": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(vals, size=vals.size, replace=True).mean() for _ in range(n)])
    lo, hi = np.percentile(boots, [(100 - ci) / 2.0, 100 - (100 - ci) / 2.0])
    return {"point": float(vals.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(vals.size)}


def summarize(values):
    arr = np.asarray(values, dtype=float)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None,
                "n": 0, "n_excluded": int(arr.size)}
    return {
        "mean": float(valid.mean()), "std": float(valid.std()),
        "median": float(np.median(valid)), "min": float(valid.min()), "max": float(valid.max()),
        "n": int(valid.size), "n_excluded": int(arr.size - valid.size),
    }
