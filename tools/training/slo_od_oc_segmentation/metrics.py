import numpy as np


def dsc(pred_bool, gt_bool):
    p = np.asarray(pred_bool, dtype=bool)
    g = np.asarray(gt_bool, dtype=bool)
    if g.sum() == 0:
        return np.nan
    inter = np.logical_and(p, g).sum()
    denom = p.sum() + g.sum()
    return float(2.0 * inter / denom) if denom > 0 else np.nan


def od_oc_sample_dice(pred_label, gt_label):
    disc = dsc(pred_label >= 1, gt_label >= 1)
    cup = dsc(pred_label == 2, gt_label == 2)
    vals = [v for v in (disc, cup) if not np.isnan(v)]
    return float(np.mean(vals)) if vals else np.nan
