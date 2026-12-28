#!/usr/bin/env python
import argparse
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval import load_cfg, _build_test_opt


def dump_targets(cfg, out_dir, max_n=None):
    from PIL import Image
    sys.path.insert(0, cfg["pix2pix_repo"])
    from data import create_dataset
    from util.util import tensor2im

    opt = _build_test_opt(cfg, "test", "latest")
    dataset = create_dataset(opt)
    atob = opt.direction == "AtoB"
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for i, data in enumerate(dataset):
        if max_n is not None and i >= max_n:
            break
        real_B = data["B" if atob else "A"]
        fn = os.path.basename(data["A_paths"][0])
        Image.fromarray(tensor2im(real_B)).save(os.path.join(out_dir, fn))
        n += 1
    return n


def compute_fid(fake_dir, real_dir, device, batch_size=50, dims=2048):
    from pytorch_fid.fid_score import calculate_fid_given_paths
    num_workers = min(8, os.cpu_count() or 1)
    return calculate_fid_given_paths([real_dir, fake_dir], batch_size, device, dims, num_workers)


def _png_count(d):
    return len(glob.glob(os.path.join(d, "*.png")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--out_dir", default=None,
                    help="read predictions / write FID CSV here instead of outputs/<run_tag>/ "
                         "(matches eval.py --out_dir; real targets are reused from "
                         "outputs/<run_tag>/id_test_targets, which are epoch-independent)")
    ap.add_argument("--smoke", type=int, default=0,
                    help="CPU dry-run on N samples; prints a (meaningless) FID, writes no CSV")
    args = ap.parse_args()

    import torch
    cfg = load_cfg(args.config)
    run_dir = os.path.join(cfg["outputs_root"], cfg["run_tag"])
    out_base = args.out_dir or run_dir
    pred_dir = os.path.join(out_base, "id_test_predictions")
    real_dir = os.path.join(run_dir, "id_test_targets")
    n_pred = _png_count(pred_dir)
    if n_pred == 0:
        sys.exit(f"no predictions found in {pred_dir}")

    if args.smoke:
        import shutil
        import tempfile
        tmp_real = tempfile.mkdtemp(prefix="fid_real_")
        tmp_fake = tempfile.mkdtemp(prefix="fid_fake_")
        dump_targets(cfg, tmp_real, max_n=args.smoke)
        for p in sorted(glob.glob(os.path.join(pred_dir, "*.png")))[:args.smoke]:
            shutil.copy(p, tmp_fake)
        fid = compute_fid(tmp_fake, tmp_real, "cpu", batch_size=min(10, args.smoke))
        print(f"SMOKE n={args.smoke} FID={fid:.4f} (numerically meaningless; pipeline OK)")
        return

    if _png_count(real_dir) != n_pred:
        print(f"dumping real targets -> {real_dir}")
        dump_targets(cfg, real_dir)
    n_real = _png_count(real_dir)
    assert n_real == n_pred, f"count mismatch: real={n_real} pred={n_pred}"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    fid = compute_fid(pred_dir, real_dir, device, args.batch_size)

    out = os.path.join(out_base, "id_test_fid.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value", "n_real", "n_fake", "dims", "note"])
        w.writerow(["fid", f"{fid:.4f}", n_real, n_pred, 2048,
                    "pytorch-fid; fake_B vs real_B at eval resolution; population metric, no bootstrap CI"])
    print(f"[{cfg['run_tag']}] FID={fid:.4f}  (n={n_pred})  -> {out}")


if __name__ == "__main__":
    main()
