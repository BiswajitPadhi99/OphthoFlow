from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DISEASES = ["copd", "dementia", "esrd", "mi", "parkinsonism", "stroke"]
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "outputs"


def latest_run_per_disease(output_root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in sorted(output_root.glob("*_singlebinary_*")):
        if not d.is_dir() or not (d / "test_results.csv").exists():
            continue
        disease = d.name.split("_singlebinary_", 1)[1]
        if disease not in DISEASES:
            continue
        found[disease] = d
    return found


def _ci(row) -> str:
    lo, hi = row.get("ci_low"), row.get("ci_high")
    if pd.isna(lo) or pd.isna(hi) or lo == "" or hi == "":
        return "(no CI)"
    return f"({float(lo):.3f}-{float(hi):.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    args = ap.parse_args()
    output_root = Path(args.output_root)

    runs = latest_run_per_disease(output_root)
    missing = [d for d in DISEASES if d not in runs]
    if missing:
        print(f"WARNING: no test_results.csv found for: {missing}")

    frames, md_rows = [], []
    for disease in DISEASES:
        if disease not in runs:
            continue
        df = pd.read_csv(runs[disease] / "test_results.csv")
        df.insert(0, "disease", disease)
        frames.append(df)

        by_metric = df.set_index("metric")
        auroc = by_metric.loc["auroc"]
        auprc = by_metric.loc["auprc"]
        trivial = float(by_metric.loc["trivial_auprc", "value"])
        n_pos = int(auroc["n_pos"])
        md_rows.append((disease, n_pos,
                        f"{float(auroc['value']):.3f} {_ci(auroc)}",
                        f"{float(auprc['value']):.3f} {_ci(auprc)}",
                        f"{trivial:.4f}"))

    if not frames:
        raise SystemExit("no per-disease results found — nothing to summarize")

    summary = pd.concat(frames, ignore_index=True)
    out_csv = output_root / "summary_all_diseases.csv"
    summary.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}  ({len(summary)} rows, {len(frames)} diseases)\n")

    print("| Disease | Test n_pos | AUROC (95% CI) | AUPRC (95% CI) | Trivial AUPRC |")
    print("|---|---|---|---|---|")
    for disease, n_pos, auroc_s, auprc_s, trivial_s in md_rows:
        print(f"| {disease} | {n_pos} | {auroc_s} | {auprc_s} | {trivial_s} |")


if __name__ == "__main__":
    main()
