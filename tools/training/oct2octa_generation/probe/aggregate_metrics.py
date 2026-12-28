#!/usr/bin/env python3
import os, sys, json, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)

METRICS = ["mae_3d", "psnr_3d", "ssim_3d", "mae_projmean", "psnr_projmean", "ssim_projmean"]
REFERENCE = {"3D": {"MAE": 2.34, "PSNR": 31.26, "SSIM": 0.905},
             "Projmean": {"MAE": 16.21, "PSNR": 21.85, "SSIM": 0.574}}


def stats(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "std": float(v.std()), "q05": float(np.quantile(v, .05)), "q25": float(np.quantile(v, .25)),
            "q75": float(np.quantile(v, .75)), "q95": float(np.quantile(v, .95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(PROJ, "outputs/metrics_per_pair.csv"))
    ap.add_argument("--out_dir", default=os.path.join(PROJ, "outputs"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    n_attempt = len(df)
    completed = df.dropna(subset=["psnr_3d"])
    n_done = len(completed)

    summary = {
        "n_pairs_attempted": n_attempt, "n_pairs_completed": n_done,
        "n_pairs_failed": n_attempt - n_done,
        "metrics": {m: stats(completed[m]) for m in METRICS},
        "stratification": {
            "by_study_group": {str(g): {m: (stats(sub[m]) or {}) for m in METRICS}
                               for g, sub in completed.groupby("study_group")},
            "by_laterality": {str(g): {m: (stats(sub[m]) or {}) for m in METRICS}
                              for g, sub in completed.groupby("laterality")},
        },
        "octa6m_reference": REFERENCE,
        "gap_to_reference": {
            "psnr_3d": stats(completed["psnr_3d"])["mean"] - REFERENCE["3D"]["PSNR"],
            "ssim_3d": stats(completed["ssim_3d"])["mean"] - REFERENCE["3D"]["SSIM"],
            "mae_3d": stats(completed["mae_3d"])["mean"] - REFERENCE["3D"]["MAE"],
            "psnr_projmean": stats(completed["psnr_projmean"])["mean"] - REFERENCE["Projmean"]["PSNR"],
            "ssim_projmean": stats(completed["ssim_projmean"])["mean"] - REFERENCE["Projmean"]["SSIM"],
            "mae_projmean": stats(completed["mae_projmean"])["mean"] - REFERENCE["Projmean"]["MAE"],
        },
        "note_projfull": "Projfull (XOCT paper 21.46 PSNR) is a retina-layer-masked projection and is "
                         "NOT reproducible for AI-READI (no ILM/OPL/BM segmentation). Omitted.",
    }
    with open(os.path.join(args.out_dir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    s3, sp = stats(completed["psnr_3d"]), stats(completed["psnr_projmean"])
    ss3, ssp = stats(completed["ssim_3d"]), stats(completed["ssim_projmean"])
    lines = [
        "# XOCT Zero-Shot OCT->OCTA on AI-READI (Maestro2 Macula 6x6) -- Metrics Summary", "",
        f"Pairs: {n_done}/{n_attempt} completed ({n_attempt - n_done} failed).", "",
        "## Headline vs XOCT OCTA-6M reference (eval3d [0,255] scale)", "",
        "| Metric | XOCT OCTA-6M (paper) | AI-READI (this run, mean) | Gap |",
        "|---|---|---|---|",
        f"| 3D PSNR | 31.26 | {s3['mean']:.2f} | {s3['mean']-31.26:+.2f} |",
        f"| 3D SSIM | 0.905 | {ss3['mean']:.3f} | {ss3['mean']-0.905:+.3f} |",
        f"| Projmean PSNR | 21.85 | {sp['mean']:.2f} | {sp['mean']-21.85:+.2f} |",
        f"| Projmean SSIM | 0.574 | {ssp['mean']:.3f} | {ssp['mean']-0.574:+.3f} |", "",
        "## Distribution (median [q05, q95])", "",
    ]
    for m in METRICS:
        st = stats(completed[m])
        lines.append(f"- **{m}**: {st['median']:.3f}  [{st['q05']:.3f}, {st['q95']:.3f}]  (mean {st['mean']:.3f})")
    lines += ["", "## By study_group (3D PSNR mean)", ""]
    for g, sub in completed.groupby("study_group"):
        st = stats(sub["psnr_3d"])
        lines.append(f"- {g}: psnr_3d mean={st['mean']:.2f} (n={st['n']})")
    lines += ["", "_Projfull omitted: needs ILM/OPL/BM layer masks AI-READI lacks._", ""]
    with open(os.path.join(args.out_dir, "inference_report.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote metrics_summary.json and inference_report.md")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
