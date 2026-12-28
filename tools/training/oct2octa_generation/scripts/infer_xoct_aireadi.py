#!/usr/bin/env python3
import os, sys, argparse
import pandas as pd, yaml, torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xoct_lib as X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(PROJ, "configs/config_xoct_zeroshot_v1.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    out_dir = os.path.join(PROJ, cfg["output_dir"])
    perm = X.load_permutation(os.path.join(PROJ, cfg["axis_resolution_json"]))
    print("permutation (manifest->XOCT):", perm, "| target", cfg["target_shape_dhw"], flush=True)

    df = pd.read_csv(cfg["dataset_csv"])
    print(f"rows: {len(df)}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    netG = X.load_generator(cfg["xoct_checkpoint"], cfg["xoct_repo"], device)

    metrics_csv = os.path.join(out_dir, "metrics_per_pair.csv")
    X.run_inference(df.to_dict("records"), cfg, netG, device, perm, metrics_csv,
                    flush_every=50, log_every=25)


if __name__ == "__main__":
    main()
