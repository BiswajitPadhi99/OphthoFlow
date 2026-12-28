#!/usr/bin/env python
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval import infer_pairs, load_cfg


def saved_epochs(run_dir):
    eps = []
    for p in glob.glob(os.path.join(run_dir, "*_net_G.pth")):
        m = re.fullmatch(r"(\d+)_net_G\.pth", os.path.basename(p))
        if m:
            eps.append(int(m.group(1)))
    return sorted(eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_val", type=int, default=300, help="val images per checkpoint (serial subset)")
    args = ap.parse_args()
    cfg = load_cfg(args.config)

    import torch
    import lpips
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    lpips_model = lpips.LPIPS(net=cfg.get("lpips_net", "alex")).to(device)

    run_dir = os.path.join(cfg["outputs_root"], cfg["run_tag"])
    epochs = saved_epochs(run_dir)
    assert epochs, f"no <epoch>_net_G.pth checkpoints under {run_dir}"

    results = []
    for ep in epochs:
        arrays, _, _ = infer_pairs(cfg, "val", ep, lpips_model, device, max_n=args.n_val)
        mean_lpips = float(np.mean(arrays["lpips"]))
        results.append((ep, len(arrays["lpips"]), mean_lpips))
        print(f"epoch {ep:>4}  n={len(arrays['lpips'])}  val_LPIPS={mean_lpips:.4f}")

    best_ep = min(results, key=lambda r: r[2])[0]
    with open(os.path.join(run_dir, "val_lpips_by_checkpoint.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "n_val", "mean_lpips"])
        w.writerows(f"{e},{n},{l:.6f}".split(",") for e, n, l in results)
    with open(os.path.join(run_dir, "best_epoch.txt"), "w") as fh:
        fh.write(str(best_ep) + "\n")
    print(f"BEST epoch={best_ep} (lowest val LPIPS) -> wrote best_epoch.txt")


if __name__ == "__main__":
    main()
