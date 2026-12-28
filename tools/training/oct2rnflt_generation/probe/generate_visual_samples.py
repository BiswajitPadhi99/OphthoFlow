#!/usr/bin/env python
import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval import infer_pairs, load_cfg
from pick_best_checkpoint import saved_epochs
from utils import make_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_cfg(args.config)

    run_dir = os.path.join(cfg["outputs_root"], cfg["run_tag"])
    grid_dir = os.path.join(run_dir, "visual_grids")
    os.makedirs(grid_dir, exist_ok=True)

    with open(os.path.join(PROJ, cfg["visual_sample_ids"])) as fh:
        names = [l.strip() for l in fh if l.strip()]

    tmp = tempfile.mkdtemp(prefix="valgrid_")
    phase_dir = os.path.join(tmp, "grid")
    os.makedirs(phase_dir)
    for n in names:
        os.symlink(os.path.join(cfg["combined_ab_root"], "val", n), os.path.join(phase_dir, n))
    sub_cfg = dict(cfg, combined_ab_root=tmp)

    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    for ep in saved_epochs(run_dir):
        _, _, triples = infer_pairs(sub_cfg, "grid", ep, lpips_model=None, device=device,
                                    max_n=len(names), grid_names=names)
        out = os.path.join(grid_dir, f"val_epoch_{int(ep):03d}.png")
        make_grid([triples[n] for n in names if n in triples], out)
        print(f"epoch {ep:>4} -> {out}  ({len(triples)} samples)")


if __name__ == "__main__":
    main()
