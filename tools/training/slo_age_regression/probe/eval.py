from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import pearsonr
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probe.dataset import OCTAgeDataset, build_eval_transform
from probe.model import CLS_PATCH_DIM, MLPHead, build_backbone, pool_cls_patch
from probe.utils import bootstrap_ci


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/{run_name}/")
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    return ap.parse_args()


@torch.no_grad()
def score_csv(csv_path: str, backbone, head, img_size: int, device,
              batch_size: int, num_workers: int, amp: bool,
              age_mean: float, age_std: float) -> tuple[np.ndarray, np.ndarray]:
    ds = OCTAgeDataset(csv_path, transform=build_eval_transform(img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=True, drop_last=False)
    backbone.eval()
    head.eval()
    preds, actuals = [], []
    autocast_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if amp else torch.cuda.amp.autocast(enabled=False)
    for imgs, age in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_ctx:
            cls, mp = backbone.forward_dual(imgs)
            pred_norm = head(pool_cls_patch(cls, mp).float())
        preds.append(pred_norm.float().cpu().numpy())
        actuals.append(age.numpy())
    pred_years = np.concatenate(preds) * age_std + age_mean
    return pred_years, np.concatenate(actuals)


def metric_fns(actual: np.ndarray, pred: np.ndarray) -> dict:
    def mae(idx): return float(np.mean(np.abs(pred[idx] - actual[idx])))
    def rmse(idx): return float(np.sqrt(np.mean((pred[idx] - actual[idx]) ** 2)))
    def pear(idx): return float(pearsonr(pred[idx], actual[idx])[0])
    def bias(idx): return float(np.mean(pred[idx] - actual[idx]))
    def loa_low(idx):
        d = pred[idx] - actual[idx]
        return float(np.mean(d) - 1.96 * np.std(d))
    def loa_high(idx):
        d = pred[idx] - actual[idx]
        return float(np.mean(d) + 1.96 * np.std(d))
    return {"mae": mae, "rmse": rmse, "pearson_r": pear,
            "ba_bias": bias, "ba_loa_low": loa_low, "ba_loa_high": loa_high}


def bland_altman_plot(actual: np.ndarray, pred: np.ndarray, bias: float,
                      loa_low: float, loa_high: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean_ax = (pred + actual) / 2
    diff = pred - actual
    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(mean_ax, diff, gridsize=60, cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax, label="image count")
    for y, label in [(bias, f"bias = {bias:.2f}"),
                      (loa_low, f"LoA low = {loa_low:.2f}"),
                      (loa_high, f"LoA high = {loa_high:.2f}")]:
        ax.axhline(y, color="red", linestyle="--", linewidth=1)
        ax.text(0.99, y, f" {label}", color="red", va="bottom", ha="right",
                transform=ax.get_yaxis_transform(), fontsize=9)
    ax.set_xlabel("Mean of predicted and actual age (years)")
    ax.set_ylabel("Predicted - actual age (years)")
    ax.set_title("Bland-Altman: OCT age regression (id_test)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    age_mean, age_std = cfg["age_mean"], cfg["age_std"]
    print(f"age_mean={age_mean:.4f} age_std={age_std:.4f} (from snapshotted config)")

    device = torch.device("cuda:0")
    backbone = build_backbone(cfg["retfound_repo"], cfg["weights_path"],
                              img_size=cfg["img_size"], device=device)
    head = MLPHead(CLS_PATCH_DIM, hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["head_state"])
    print(f"loaded best.pt from epoch={ckpt['epoch']}  val_mae={ckpt['val_mae']:.4f} years")

    t0 = time.time()
    pred, actual = score_csv(cfg["test_csv"], backbone, head, cfg["img_size"], device,
                             cfg["batch_size"], cfg["num_workers"], cfg["amp"],
                             age_mean, age_std)
    print(f"scored {len(pred)} test images in {time.time()-t0:.1f}s")

    fns = metric_fns(actual, pred)
    rng = np.random.default_rng(cfg["seed"])
    n = len(actual)
    full = np.arange(n)
    results = {}
    for name, fn in fns.items():
        point = fn(full)
        lo, hi = bootstrap_ci(fn, n, rng, n_resamples=args.n_bootstrap)
        results[name] = (point, lo, hi)
        print(f"{name:12s} = {point:.4f}  CI95=[{lo:.4f}, {hi:.4f}]")

    trivial_mae = float(np.mean(np.abs(age_mean - actual)))
    trivial_rmse = float(np.sqrt(np.mean((age_mean - actual) ** 2)))
    print(f"trivial_mae  = {trivial_mae:.4f}  (predict age_mean={age_mean:.2f} for all rows)")
    print(f"trivial_rmse = {trivial_rmse:.4f}")

    res_path = run_dir / "test_results.csv"
    with open(res_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "ci_low", "ci_high", "n_bootstrap"])
        for name, (point, lo, hi) in results.items():
            w.writerow([name, f"{point:.6f}", f"{lo:.6f}", f"{hi:.6f}", args.n_bootstrap])
        w.writerow(["trivial_mae", f"{trivial_mae:.6f}", "", "", ""])
        w.writerow(["trivial_rmse", f"{trivial_rmse:.6f}", "", "", ""])
    print(f"wrote {res_path}")

    df = pd.read_csv(cfg["test_csv"])
    assert len(df) == n, f"row mismatch: csv={len(df)} scored={n}"
    df_out = pd.DataFrame({
        "eid": df["eid"], "image_path": df["image_path"],
        "age_actual": actual, "age_pred": pred, "residual": pred - actual,
    })
    pred_path = run_dir / "predictions.csv"
    df_out.to_csv(pred_path, index=False)
    print(f"wrote {pred_path}")

    ba_path = run_dir / "bland_altman.png"
    bland_altman_plot(actual, pred, results["ba_bias"][0],
                      results["ba_loa_low"][0], results["ba_loa_high"][0], ba_path)
    print(f"wrote {ba_path}")


if __name__ == "__main__":
    main()
