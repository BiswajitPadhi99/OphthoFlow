#!/usr/bin/env python
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_reject import PROBES, REJECT_IDX, decide, probs_for
from model import build_model
from utils import load_config

TAUS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90,
        0.95, 0.98, 0.99, 0.995, 0.999]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--ckpt", default="best.pt", help="checkpoint filename inside run_dir")
    a = ap.parse_args()

    cfg = load_config(os.path.join(a.run_dir, "config.yaml"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(torch.load(os.path.join(a.run_dir, a.ckpt),
                                     map_location=device))

    val = pd.read_csv(cfg["val_csv"])
    ood = pd.read_csv(cfg["ood_test_csv"])
    items = [json.loads(l) for l in open(PROBES)]
    pr = pd.DataFrame([{"family": i["is_probe"], "source": i["probe_source"],
                        "path": i["image_path"]} for i in items])
    pr = pr[pr["path"].map(os.path.isfile)].drop_duplicates("path").reset_index(drop=True)

    P = {
        "val":   (probs_for(val["image_path"].tolist(), model, cfg, device), val),
        "ood":   (probs_for(ood["image_path"].tolist(), model, cfg, device), ood),
        "probe": (probs_for(pr["path"].tolist(), model, cfg, device), pr),
    }

    vp, vdf = P["val"]
    op, odf = P["ood"]
    pp, pdf = P["probe"]
    v_pos, v_neg = vdf["target"].values != REJECT_IDX, vdf["target"].values == REJECT_IDX
    oct_mask = odf["target"].values == 1
    adv = pdf["family"].str.startswith("adversarial").values
    absten = (pdf["family"] == "abstention").values

    print(f"\n{'tau':>6} | {'val FR+':>8} {'val rej-':>9} | {'OOD acc':>8} {'OCTDL R':>8} "
          f"{'OCT->rej':>9} | {'catch':>7} {'abst FR':>8}")
    print("-" * 78)
    rows = []
    for t in TAUS:
        vr, va, _ = decide(vp, t)
        orj, oa, _ = decide(op, t)
        prj, _, _ = decide(pp, t)

        val_fr = vr[v_pos].mean()
        val_rec = vr[v_neg].mean()
        ood_correct = (~orj) & (oa == odf["target"].values)
        ood_acc = ood_correct.mean()
        oct_rec = ood_correct[oct_mask].mean()
        oct_to_rej = orj[oct_mask].mean()
        catch, abst_fr = prj[adv].mean(), prj[absten].mean()
        print(f"{t:6.3f} | {val_fr:8.2%} {val_rec:9.1%} | {ood_acc:8.4f} {oct_rec:8.1%} "
              f"{oct_to_rej:9.1%} | {catch:7.1%} {abst_fr:8.2%}")
        rows.append(dict(tau=t, val_false_reject=val_fr, val_reject_recall=val_rec,
                         ood_acc=ood_acc, octdl_recall=oct_rec, oct_to_reject=oct_to_rej,
                         probe_catch=catch, abstention_false_reject=abst_fr))

    stem = os.path.splitext(a.ckpt)[0]
    suffix = "" if stem == "best" else f"_{stem}"
    out = os.path.join(a.run_dir, f"tau_sweep{suffix}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nv1 reference (no reject class): OOD acc 0.9360, OCTDL recall 80.8%")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
