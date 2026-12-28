import argparse
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from inference._common import load_prediction
from evaluation import _metrics as M
from evaluation import _overlays as OV

PER_SAMPLE_COLS = {
    "od_oc": ["image_id", "dsc_disc", "dsc_cup", "iou_disc", "iou_cup",
              "hd95_disc", "hd95_cup", "dsc_mean", "iou_mean"],
    "vessel_binary": ["image_id", "dsc", "iou", "cldice"],
    "dr_lesion": ["image_id", "dsc", "iou", "precision", "recall"],
}
RANK_KEY = {"od_oc": "dsc_mean", "vessel_binary": "dsc", "dr_lesion": "dsc"}


def build_dataset(cfg):
    module = importlib.import_module(cfg["loader_module"])
    cls = getattr(module, cfg["loader_class"])
    kwargs = {}
    if cfg.get("subset"):
        kwargs["subset"] = cfg["subset"]
    return cls(cfg["samples_csv"], image_size=cfg.get("image_size", 640), **kwargs)


def _nanmean(xs):
    xs = [x for x in xs if not np.isnan(x)]
    return float(np.mean(xs)) if xs else np.nan


def per_sample_metrics(task_type, gt, pred, prediction_class=None):
    if task_type == "od_oc":
        disc_gt, disc_pred = (gt >= 1), (pred >= 1)
        cup_gt, cup_pred = (gt == 2), (pred == 2)
        row = {
            "dsc_disc": M.dsc(disc_pred, disc_gt), "dsc_cup": M.dsc(cup_pred, cup_gt),
            "iou_disc": M.iou(disc_pred, disc_gt), "iou_cup": M.iou(cup_pred, cup_gt),
            "hd95_disc": M.hd95(disc_pred, disc_gt), "hd95_cup": M.hd95(cup_pred, cup_gt),
        }
        row["dsc_mean"] = _nanmean([row["dsc_disc"], row["dsc_cup"]])
        row["iou_mean"] = _nanmean([row["iou_disc"], row["iou_cup"]])
        return row
    if task_type == "vessel_binary":
        g, p = (gt > 0), (pred > 0)
        return {"dsc": M.dsc(p, g), "iou": M.iou(p, g), "cldice": M.cldice(p, g)}
    if task_type == "dr_lesion":
        g, p = (gt > 0), (pred > 0)
        return {"dsc": M.dsc(p, g), "iou": M.iou(p, g),
                "precision": M.precision(p, g), "recall": M.recall(p, g)}
    raise ValueError(task_type)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None, help="defaults to configs/<dataset>.yaml")
    ap.add_argument("--predictions_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    config_path = args.config or os.path.join(ROOT, "configs", f"{args.dataset}.yaml")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    task_type = cfg["task_type"]
    os.makedirs(args.output_dir, exist_ok=True)

    preds_df = pd.read_csv(os.path.join(args.predictions_dir, "predictions.csv"))
    dataset = build_dataset(cfg)
    id2idx = {str(r["image_id"]): i for i, r in dataset.df.iterrows()}

    per_sample, cache, n_excluded = [], {}, 0
    for _, prow in preds_df.iterrows():
        image_id = str(prow["image_id"])
        if image_id not in id2idx:
            n_excluded += 1
            continue
        item = dataset[id2idx[image_id]]
        gt = item["mask"].numpy()
        pred = load_prediction(prow["prediction_path"])
        metrics = per_sample_metrics(task_type, gt, pred, cfg.get("prediction_class"))
        metrics["image_id"] = image_id
        per_sample.append(metrics)
        cache[image_id] = {"image": item["image_original"], "gt": gt, "pred": pred}

    cols = PER_SAMPLE_COLS[task_type]
    ps_df = pd.DataFrame(per_sample)[cols] if per_sample else pd.DataFrame(columns=cols)
    ps_path = os.path.join(args.output_dir, "per_sample.csv")
    ps_df.to_csv(ps_path, index=False)

    metric_cols = [c for c in cols if c != "image_id"]
    summary = {"dataset": cfg["dataset_name"], "task_type": task_type,
               "sample_count": int(len(ps_df)), "n_excluded_missing": int(n_excluded),
               "paper_table": cfg.get("paper_table"),
               "paper_linear_dsc": cfg.get("paper_linear_dsc"),
               "paper_finetune_dsc": cfg.get("paper_finetune_dsc"),
               "metrics": {}}
    for c in metric_cols:
        vals = ps_df[c].tolist() if len(ps_df) else []
        stats = M.summarize(vals)
        stats["bootstrap_ci"] = M.bootstrap_ci(vals, n=cfg.get("bootstrap_n", 1000),
                                               seed=cfg.get("bootstrap_seed", 42))
        summary["metrics"][c] = stats
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    rk = RANK_KEY[task_type]
    ranked = ps_df.dropna(subset=[rk]).sort_values(rk, ascending=False).reset_index(drop=True)
    ov_dir = os.path.join(args.output_dir, "overlays")
    entries, seen = [], set()
    k = min(5, len(ranked))
    sel = list(range(k)) + list(range(len(ranked) - k, len(ranked)))
    for pos in sel:
        if pos in seen or pos < 0:
            continue
        seen.add(pos)
        r = ranked.iloc[pos]
        image_id = r["image_id"]
        dsc_val = float(r[rk])
        is_best = pos < k
        rank_label = f"best_{pos+1:02d}" if is_best else f"worst_{len(ranked)-pos:02d}"
        c = cache[image_id]
        OV.save_individual(ov_dir, rank_label, image_id, dsc_val, c["image"], c["gt"], c["pred"], task_type)
        entries.append({"rank_label": rank_label, "image_id": image_id, "dsc": dsc_val,
                        "image": c["image"], "gt": c["gt"], "pred": c["pred"]})
    if entries:
        OV.save_comparison_grid(os.path.join(ov_dir, "comparison_grid.png"), entries, task_type)

    print(f"dataset={args.dataset} task={task_type} n={len(ps_df)} excluded={n_excluded}")
    for c in metric_cols:
        s = summary["metrics"][c]
        if s["mean"] is not None:
            print(f"  {c:10s} mean={s['mean']:.4f} std={s['std']:.4f} "
                  f"median={s['median']:.4f} n={s['n']} (excl {s['n_excluded']})")
    print(f"per_sample.csv -> {ps_path}; overlays -> {ov_dir}")


if __name__ == "__main__":
    main()
