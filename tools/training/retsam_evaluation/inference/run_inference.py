import argparse
import csv
import importlib
import os
import sys
import time

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from inference._common import (
    load_model, make_predictor, extract_prediction, save_prediction, task_names,
)


def build_dataset(cfg):
    module = importlib.import_module(cfg["loader_module"])
    cls = getattr(module, cfg["loader_class"])
    kwargs = {}
    if cfg.get("subset"):
        kwargs["subset"] = cfg["subset"]
    return cls(cfg["samples_csv"], image_size=cfg.get("image_size", 640), **kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_samples", type=int, default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    if cfg.get("skip_inference"):
        reason = cfg.get("skip_reason") or "skip_inference set in config"
        with open(os.path.join(os.path.dirname(args.output_dir.rstrip("/")), "SKIPPED.md"), "w") as f:
            f.write(f"# {cfg['dataset_name']} — inference skipped\n\nReason: {reason}\n")
        print(f"SKIPPED {cfg['dataset_name']}: {reason}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = build_dataset(cfg)
    n_total = len(dataset)
    n_run = min(n_total, args.max_samples) if args.max_samples else n_total
    print(f"dataset={args.dataset} task={cfg['task_type']} samples={n_total} running={n_run} device={device}")

    model = load_model(cfg["checkpoint"], cfg["output_channels"], device=device)
    predictor = make_predictor(device=device, enable_noise_filter=True)
    tnames = task_names()
    pred_class = cfg.get("prediction_class")

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=lambda b: b[0])

    rows, errors = [], []
    t0 = time.time()
    for i, item in enumerate(loader):
        if i >= n_run:
            break
        image_id = item["image_id"]
        try:
            image_tensor = item["image_tensor"].unsqueeze(0)
            preds = predictor.predict(model, image_tensor, task_names=tnames)
            pred_np = extract_prediction(preds, cfg["task_type"], prediction_class=pred_class)
            out_png = os.path.join(args.output_dir, f"{image_id}.png")
            save_prediction(pred_np, out_png)
            rows.append({
                "image_id": image_id,
                "prediction_path": out_png,
                "mask_path": str(dataset.df.iloc[i]["mask_path"]),
                "image_path": str(dataset.df.iloc[i]["image_path"]),
                "image_original_shape": "x".join(map(str, item["original_shape"])),
                "crop_coords": "_".join(map(str, item["crop_coords"])),
            })
        except Exception as e:
            errors.append((image_id, repr(e)))
            print(f"  ERROR {image_id}: {e}")

    csv_path = os.path.join(args.output_dir, "predictions.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "prediction_path", "mask_path",
                                          "image_path", "image_original_shape", "crop_coords"])
        w.writeheader()
        w.writerows(rows)

    dt = time.time() - t0
    print(f"DONE: {len(rows)} predictions, {len(errors)} errors, {dt:.1f}s "
          f"({dt/max(len(rows),1):.2f}s/img). predictions.csv -> {csv_path}")
    if errors:
        print(f"errors: {errors[:5]}")


if __name__ == "__main__":
    main()
