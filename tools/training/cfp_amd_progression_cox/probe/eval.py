from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import CoxDataset, build_eval_transform
from probe.model import MLPHead, build_backbone, head_in_dim, pool_features
from probe.utils import bootstrap_ci, concordance

LATE_AMD_TIME_COL = "late_amd_time"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=None)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path, event_column, duration_column, path_column, backbone, head,
              pool, img_size, device, batch_size, num_workers, amp):
    ds = CoxDataset(csv_path, event_column, duration_column, path_column,
                    transform=build_eval_transform(img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=True, drop_last=False)
    backbone.eval()
    head.eval()
    risks = []
    bb_autocast = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, _evs, _durs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with bb_autocast:
            cls, mp = backbone.forward_dual(imgs)
        feats = pool_features(cls, mp, pool).float()
        log_h = head(feats)
        risks.append(log_h.float().cpu().numpy())
    return np.concatenate(risks), ds.df


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    event_column = cfg["event_column"]
    duration_column = cfg["duration_column"]
    path_column = cfg["path_column"]
    pid_column = cfg["pid_column"]
    eye_column = cfg["eye_column"]
    nb = args.n_bootstrap if args.n_bootstrap is not None else cfg.get("bootstrap_n", 1000)

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(head_in_dim(cfg["pool"]), hidden_dim=cfg["hidden_dim"],
                   dropout=cfg["dropout"]).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  val_cindex={ckpt['val_cindex']:.4f}")
    print("TASK: AREDS Cox progression (time-to-event survival) — C-index only")

    t0 = time.time()
    risk, df = score_csv(cfg["test_csv"], event_column, duration_column, path_column,
                         backbone, head, cfg["pool"], cfg["img_size"], device,
                         cfg["batch_size"], cfg["num_workers"], cfg["amp"])
    print(f"test: scored {len(risk)} rows in {time.time()-t0:.1f}s")
    if len(df) != len(risk):
        raise SystemExit("scored risk length != test dataframe length")

    events = df[event_column].to_numpy().astype(float)
    deltas = df[duration_column].to_numpy().astype(float)
    rng = np.random.default_rng(cfg["seed"])

    ci_img = concordance(deltas, risk, events)
    ci_img_ci = bootstrap_ci(lambda i: concordance(deltas[i], risk[i], events[i]), len(risk), rng, nb)
    print(f"cindex_per_image = {ci_img:.4f}  CI=[{ci_img_ci[0]:.4f},{ci_img_ci[1]:.4f}]  (n_img={len(risk)})")

    df = df.copy()
    df["_risk"] = risk
    g = df.groupby([pid_column, eye_column], sort=False)
    if not (g[event_column].nunique() == 1).all():
        raise SystemExit("per-eye guard failed: event is not constant within some (pid, eye)")
    if not (g[LATE_AMD_TIME_COL].nunique() == 1).all():
        raise SystemExit("per-eye guard failed: late_amd_time is not constant within some (pid, eye)")
    eye = g.agg(
        event=(event_column, "first"),
        duration=(LATE_AMD_TIME_COL, "first"),
        risk_mean=("_risk", "mean"),
        risk_max=("_risk", "max"),
    ).reset_index()
    eye_events = eye["event"].to_numpy().astype(float)
    eye_dur = eye["duration"].to_numpy().astype(float)
    eye_mean = eye["risk_mean"].to_numpy()
    eye_max = eye["risk_max"].to_numpy()
    n_eye = len(eye)

    ci_mean = concordance(eye_dur, eye_mean, eye_events)
    ci_mean_ci = bootstrap_ci(lambda i: concordance(eye_dur[i], eye_mean[i], eye_events[i]), n_eye, rng, nb)
    ci_max = concordance(eye_dur, eye_max, eye_events)
    ci_max_ci = bootstrap_ci(lambda i: concordance(eye_dur[i], eye_max[i], eye_events[i]), n_eye, rng, nb)
    print(f"cindex_eye_mean  = {ci_mean:.4f}  CI=[{ci_mean_ci[0]:.4f},{ci_mean_ci[1]:.4f}]  (n_eye={n_eye})")
    print(f"cindex_eye_max   = {ci_max:.4f}  CI=[{ci_max_ci[0]:.4f},{ci_max_ci[1]:.4f}]  (n_eye={n_eye})")

    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap", "aggregation"])
        w.writerow(["cindex_per_image", f"{ci_img:.6f}", f"{ci_img_ci[0]:.6f}", f"{ci_img_ci[1]:.6f}", nb, "per_image"])
        w.writerow(["cindex_eye_mean", f"{ci_mean:.6f}", f"{ci_mean_ci[0]:.6f}", f"{ci_mean_ci[1]:.6f}", nb, "eye_mean"])
        w.writerow(["cindex_eye_max", f"{ci_max:.6f}", f"{ci_max_ci[0]:.6f}", f"{ci_max_ci[1]:.6f}", nb, "eye_max"])
    print(f"wrote {res_path}")

    pred_path = run_dir / "predictions.csv"
    pd.DataFrame({
        "pid": df[pid_column],
        "eye": df[eye_column],
        "side": df["side"],
        "field": df["field"],
        "img_time": df["img_time"],
        "image_path": df[path_column],
        "event": df[event_column].astype(int),
        "delta": df[duration_column].astype(int),
        "risk_score": risk,
    }).to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
