#!/usr/bin/env python
import argparse
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from utils import (DISEASES, METRICS, disease_of, sample_metrics,
                   write_results_csv, write_per_disease_csv, make_grid)


def load_cfg(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def _build_test_opt(cfg, phase, epoch):
    import torch
    sys.path.insert(0, cfg["pix2pix_repo"])
    from options.test_options import TestOptions
    sys.argv = [
        "eval.py",
        "--dataroot", cfg["combined_ab_root"],
        "--name", cfg["run_tag"],
        "--model", "pix2pix",
        "--direction", cfg["direction"],
        "--norm", cfg.get("norm", "batch"),
        "--input_nc", "3", "--output_nc", "3",
        "--checkpoints_dir", cfg["outputs_root"],
        "--phase", phase,
        "--epoch", str(epoch),
        "--num_test", str(10 ** 9),
        "--eval",
        "--load_size", "256", "--crop_size", "256",
        "--no_flip",
    ]
    opt = TestOptions().parse()
    opt.num_threads, opt.batch_size, opt.serial_batches, opt.no_flip = 0, 1, True, True
    opt.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return opt


def infer_pairs(cfg, phase, epoch, lpips_model, device, max_n=None,
                save_pred_dir=None, grid_names=None):
    from PIL import Image
    sys.path.insert(0, cfg["pix2pix_repo"])
    from data import create_dataset
    from models import create_model
    from util.util import tensor2im

    opt = _build_test_opt(cfg, phase, epoch)
    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)
    if opt.eval:
        model.eval()

    if save_pred_dir:
        os.makedirs(save_pred_dir, exist_ok=True)
    grid_names = set(grid_names or [])
    arrays = {m: [] for m in METRICS}
    diseases, triples = [], {}

    for i, data in enumerate(dataset):
        if max_n is not None and i >= max_n:
            break
        model.set_input(data)
        model.test()
        vis = model.get_current_visuals()
        pred = tensor2im(vis["fake_B"]).astype(np.float32) / 255.0
        tgt = tensor2im(vis["real_B"]).astype(np.float32) / 255.0
        inp = tensor2im(vis["real_A"]).astype(np.float32) / 255.0
        fn = os.path.basename(model.get_image_paths()[0])
        sm = sample_metrics(pred, tgt, lpips_model, device)
        for m in METRICS:
            arrays[m].append(sm[m])
        diseases.append(disease_of(fn))
        if save_pred_dir:
            Image.fromarray((pred * 255).round().astype(np.uint8)).save(os.path.join(save_pred_dir, fn))
        if fn in grid_names:
            triples[fn] = (inp, tgt, pred)
    return arrays, diseases, triples


def run_eval(cfg, epoch, out_dir=None):
    import torch
    import lpips
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    lpips_model = lpips.LPIPS(net=cfg.get("lpips_net", "alex")).to(device)

    out_base = out_dir or os.path.join(cfg["outputs_root"], cfg["run_tag"])
    os.makedirs(os.path.join(out_base, "visual_grids"), exist_ok=True)
    with open(os.path.join(PROJ, cfg["id_test_visual_sample_ids"])) as fh:
        grid_names = [l.strip() for l in fh if l.strip()]

    arrays, diseases, triples = infer_pairs(
        cfg, "test", epoch, lpips_model, device,
        save_pred_dir=os.path.join(out_base, "id_test_predictions"),
        grid_names=grid_names)

    write_results_csv(os.path.join(out_base, "id_test_results.csv"), arrays, cfg.get("bootstrap_n", 1000))
    write_per_disease_csv(os.path.join(out_base, "id_test_per_disease.csv"), arrays, diseases)
    make_grid([triples[n] for n in grid_names if n in triples],
              os.path.join(out_base, "visual_grids", "id_test_best.png"))

    print(f"[{cfg['run_tag']}] epoch={epoch} n={len(diseases)}")
    for m in METRICS:
        print(f"  {m:6s} mean={np.mean(arrays[m]):.4f}")
    print("wrote:", os.path.join(out_base, "id_test_results.csv"))


def selftest():
    import tempfile
    import lpips
    rng = np.random.default_rng(0)
    lpips_model = lpips.LPIPS(net="alex")
    arrays = {m: [] for m in METRICS}
    diseases = []
    for i in range(20):
        tgt = rng.random((256, 256, 3)).astype(np.float32)
        tgt = np.repeat(tgt[..., :1], 3, axis=2)
        pred = np.clip(tgt + rng.normal(0, 0.1, tgt.shape).astype(np.float32), 0, 1)
        sm = sample_metrics(pred, tgt, lpips_model, "cpu")
        for m in METRICS:
            arrays[m].append(sm[m])
        diseases.append(DISEASES[i % 3])

    d = tempfile.mkdtemp()
    res, perd = os.path.join(d, "r.csv"), os.path.join(d, "pd.csv")
    write_results_csv(res, arrays, n_boot=200)
    write_per_disease_csv(perd, diseases=diseases, arrays=arrays)

    import csv
    rows = list(csv.DictReader(open(res)))
    assert [r["metric"] for r in rows] == METRICS, rows
    assert all(np.isfinite(float(r["value"])) and float(r["ci_low"]) <= float(r["value"]) <= float(r["ci_high"]) for r in rows)
    pdrows = list(csv.DictReader(open(perd)))
    assert [r["disease"] for r in pdrows] == DISEASES + ["ALL"], pdrows
    assert int([r for r in pdrows if r["disease"] == "ALL"][0]["n"]) == 20
    print("SELFTEST PASS")
    for r in rows:
        print(f"  {r['metric']:6s} {float(r['value']):.4f}  [{float(r['ci_low']):.4f}, {float(r['ci_high']):.4f}]")
    print("per-disease rows:", [(r["disease"], r["n"]) for r in pdrows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--epoch", default="latest")
    ap.add_argument("--out_dir", default=None,
                    help="write predictions/CSVs/grid here instead of outputs/<run_tag>/ "
                         "(non-destructive eval of an arbitrary checkpoint)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.config:
        ap.error("--config required unless --selftest")
    run_eval(load_cfg(args.config), args.epoch, args.out_dir)


if __name__ == "__main__":
    main()
