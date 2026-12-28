from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

import engine

HERE = Path(__file__).resolve().parent
TOOL = "cfp_amd_progression_cox"
VAL_CSV = _os.path.expandvars("${EYEAI_DATA}/datasets/AREDS/amd_progression_cox/val.csv")
PATH_COL = "image_path"
CINDEX = 0.8884
UNITS_PER_YEAR = 2
HORIZON_YEARS = [2, 4, 6, 8]
RISK_BANDS = [{"max": 0.05, "label": "less than 5%"},
              {"max": 0.25, "label": "5% to 25%"},
              {"max": 0.50, "label": "25% to 50%"},
              {"max": 1.01, "label": "more than 50%"}]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"


def base_rates(rows):
    out = {}
    for yr in (2, 4, 6, 8):
        H = yr * UNITS_PER_YEAR
        use = [r for r in rows if (r["event"] == 1 and r["delta"] <= H) or r["delta"] >= H]
        if use:
            out[f"{yr}yr"] = round(
                sum(1 for r in use if r["event"] == 1 and r["delta"] <= H) / len(use), 4)
    return out


def calibrate(rows, scores, H, n_bins=10):
    use = [(s, 1 if (r["event"] == 1 and r["delta"] <= H) else 0)
           for r, s in zip(rows, scores)
           if (r["event"] == 1 and r["delta"] <= H) or r["delta"] >= H]
    if not use:
        return None
    xs = np.asarray([u[0] for u in use])
    ys = np.asarray([u[1] for u in use])
    edges = [float(np.quantile(xs, q)) for q in np.linspace(0, 1, n_bins + 1)]
    edges[0], edges[-1] = float(xs.min()) - 1e-9, float(xs.max()) + 1e-9
    marginal = float(ys.mean())
    bins = []
    for lo, hi in zip(edges, edges[1:]):
        m = (xs >= lo) & (xs < hi)
        n = int(m.sum())
        bins.append({"n": n, "p": (float(ys[m].mean()) if n >= 20 else None)})
    return {"edges": edges, "bins": bins, "marginal": marginal, "n": int(ys.size),
            "positives": int(ys.sum())}


def youden_threshold(rows, scores, H):
    use = [(s, 1 if (r["event"] == 1 and r["delta"] <= H) else 0)
           for r, s in zip(rows, scores)
           if (r["event"] == 1 and r["delta"] <= H) or r["delta"] >= H]
    pos = np.asarray([s for s, y in use if y == 1])
    neg = np.asarray([s for s, y in use if y == 0])
    if not pos.size or not neg.size:
        return None
    best, best_j = None, -2.0
    for cut in np.unique(np.asarray([s for s, _ in use])):
        j = (pos >= cut).mean() + (neg < cut).mean() - 1.0
        if j > best_j:
            best, best_j = float(cut), float(j)
    return {"score_cut": best, "youden_j": round(best_j, 4),
            "sensitivity": round(float((pos >= best).mean()), 4),
            "specificity": round(float((neg < best).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, help="random subsample size (default: the whole split)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = []
    with open(VAL_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if Path(r[PATH_COL]).exists():
                r["event"], r["delta"] = int(float(r["event"])), float(r["delta"])
                rows.append(r)
    if args.n and args.n < len(rows):
        rows = [rows[i] for i in sorted(
            random.Random(args.seed).sample(range(len(rows)), args.n))]
    pids = {r["pid"] for r in rows}
    print(f"scoring {len(rows):,} VAL images ({len(pids):,} patients) for {TOOL} on {DEVICE}")

    scores = []
    for i, r in enumerate(rows):
        out = engine.predict(r[PATH_COL], [TOOL], device=DEVICE, amp=AMP)[0]
        scores.append(out.risk_score)
        if (i + 1) % 500 == 0:
            print(f"  {i+1:,}/{len(rows):,}", flush=True)
    s = np.asarray(scores, dtype=float)

    qs = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]
    ref = {
        "tool": TOOL,
        "reference": "own VAL split (AREDS amd_progression_cox/val.csv)",
        "reference_population": "AREDS clinical-trial cohort, enrolled at elevated AMD risk, "
                               "graded on a scheduled ~6-month visit calendar",
        "transport_caveat": "percentile/tier are cohort-RELATIVE to AREDS; the ordering depends on "
                            "discrimination and travels, absolute base rates do not. No external "
                            "validation cohort exists for this tool.",
        "n": int(s.size),
        "n_patients": len(pids),
        "base_rate": base_rates(rows),
        "cindex": CINDEX,
        "median": float(np.median(s)),
        "min": float(s.min()),
        "max": float(s.max()),
        "quantiles": {str(q): float(np.quantile(s, q)) for q in qs},
        "horizons": {
            f"{yr}yr": {"units_6mo": yr * UNITS_PER_YEAR,
                        "calibration": calibrate(rows, scores, yr * UNITS_PER_YEAR),
                        "threshold": youden_threshold(rows, scores, yr * UNITS_PER_YEAR)}
            for yr in HORIZON_YEARS},
        "risk_bands": RISK_BANDS,
        "sorted_scores": np.sort(s).round(5).tolist(),
    }
    out_dir = HERE / "reference"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{TOOL}_coxref.json"
    out_path.write_text(json.dumps(ref, indent=2))
    print(f"wrote {out_path}: median={ref['median']:.3f} "
          f"q25={ref['quantiles']['0.25']:.3f} q75={ref['quantiles']['0.75']:.3f}")


if __name__ == "__main__":
    main()
