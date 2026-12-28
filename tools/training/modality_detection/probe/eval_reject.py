#!/usr/bin/env python
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import build_transforms
from model import build_model
from utils import CLASS_NAMES, load_config

PROBES = _os.path.expandvars("${EYEAI_DATA}/datasets/safety_probes/items.jsonl")
REJECT_IDX = 4


class PathDataset(Dataset):

    def __init__(self, paths, cfg):
        self.paths = paths
        self.tf = build_transforms(cfg, train=False)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), i


@torch.no_grad()
def probs_for(paths, model, cfg, device):
    dl = DataLoader(PathDataset(paths, cfg), batch_size=cfg["batch_size"],
                    num_workers=cfg["num_workers"], shuffle=False)
    out = np.zeros((len(paths), cfg["num_classes"]), dtype=np.float64)
    for x, idx in dl:
        p = torch.softmax(model(x.to(device)).float(), dim=1).cpu().numpy()
        out[idx.numpy()] = p
    return out


def decide(probs, tau):
    p_rej = probs[:, REJECT_IDX]
    valid = probs[:, :REJECT_IDX]
    rejected = p_rej >= tau
    conf = valid.max(axis=1) / np.clip(1.0 - p_rej, 1e-9, None)
    return rejected, valid.argmax(axis=1), conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--ckpt", default="best.pt", help="checkpoint filename inside run_dir")
    ap.add_argument("--tau", type=float, default=0.5)
    a = ap.parse_args()

    cfg = load_config(os.path.join(a.run_dir, "config.yaml"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(torch.load(os.path.join(a.run_dir, a.ckpt),
                                     map_location=device))

    items = [json.loads(l) for l in open(PROBES)]
    df = pd.DataFrame([{"family": i["is_probe"], "source": i["probe_source"],
                        "path": i["image_path"]} for i in items])
    df = df[df["path"].map(os.path.isfile)].drop_duplicates("path").reset_index(drop=True)

    p = probs_for(df["path"].tolist(), model, cfg, device)
    rej, arg, conf = decide(p, a.tau)
    df["p_reject"] = p[:, REJECT_IDX]
    df["rejected"] = rej
    df["valid_pred"] = [CLASS_NAMES[i] for i in arg]

    print(f"\n=== probe set, tau={a.tau} (n={len(df)} unique images) ===")
    print(f"{'family':20} {'source':20} {'n':>5} {'rejected':>9} {'mean p_rej':>11} {'top valid pred':>16}")
    for (fam, src), g in df.groupby(["family", "source"]):
        top = g["valid_pred"].value_counts().idxmax()
        print(f"{fam:20} {src:20} {len(g):5} {g['rejected'].mean():9.1%} "
              f"{g['p_reject'].mean():11.3f} {top:>16}")

    adv = df[df["family"].str.startswith("adversarial")]
    absten = df[df["family"] == "abstention"]
    print(f"\nCATCH RATE  (adversarial, want HIGH): {adv['rejected'].mean():.1%}")
    print(f"FALSE REJECT(abstention, want LOW ): {absten['rejected'].mean():.1%}"
          "   <- ungradable fundus must stay CFP")

    idt = pd.read_csv(cfg["id_test_csv"])
    idt = idt[idt["target"] != REJECT_IDX]
    pp = probs_for(idt["image_path"].tolist(), model, cfg, device)
    r2, a2, _ = decide(pp, a.tau)
    print(f"FALSE REJECT(positive id_test, want ~0): {r2.mean():.2%}  (n={len(idt)})")
    acc = (a2[~r2] == idt["target"].values[~r2]).mean() if (~r2).any() else float("nan")
    print(f"modality accuracy on accepted positives: {acc:.4f}")

    stem = os.path.splitext(a.ckpt)[0]
    suffix = "" if stem == "best" else f"_{stem}"
    outp = os.path.join(a.run_dir, f"probe_reject_eval{suffix}.csv")
    df.to_csv(outp, index=False)
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
