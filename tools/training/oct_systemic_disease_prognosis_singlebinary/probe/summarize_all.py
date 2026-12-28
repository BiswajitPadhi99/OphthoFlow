from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

DISEASE_ORDER = ["copd", "dementia", "esrd", "mi", "parkinsonism", "stroke"]
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "outputs"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    return ap.parse_args()


def read_results(path: Path) -> dict:
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            out[row["metric"]] = row
    return out


def fmt_ci(r: dict) -> str:
    lo, hi = r.get("ci_low", ""), r.get("ci_high", "")
    return f"[{float(lo):.4f},{float(hi):.4f}]" if lo not in ("", None) else "n/a (no CI)"


def main():
    args = parse_args()
    out_root = Path(args.output_root)

    latest: dict[str, Path] = {}
    for cfg_path in out_root.glob("*/config.yaml"):
        run_dir = cfg_path.parent
        if not (run_dir / "test_results.csv").exists():
            continue
        disease = yaml.safe_load(open(cfg_path)).get("disease")
        if disease is None:
            continue
        if disease not in latest or run_dir.stat().st_mtime > latest[disease].stat().st_mtime:
            latest[disease] = run_dir

    header = ["disease", "run_name", "n_pos", "n_valid", "trivial_auprc",
              "auroc", "auroc_ci", "auprc", "auprc_ci",
              "f1", "precision", "recall", "specificity", "f1_threshold",
              "sens@spec0.90", "sens@spec0.95", "sens@spec0.99"]
    rows = []
    for d in DISEASE_ORDER:
        if d not in latest:
            rows.append({"disease": d, "run_name": "MISSING"})
            print(f"[warn] no evaluated run found for {d}")
            continue
        run_dir = latest[d]
        res = read_results(run_dir / "test_results.csv")

        def val(m): return res.get(m, {}).get("value", "")
        row = {
            "disease": d, "run_name": run_dir.name,
            "n_pos": res.get("auroc", {}).get("n_pos", ""),
            "n_valid": res.get("auroc", {}).get("n_valid", ""),
            "trivial_auprc": val("trivial_auprc"),
            "auroc": val("auroc"), "auroc_ci": fmt_ci(res.get("auroc", {})),
            "auprc": val("auprc"), "auprc_ci": fmt_ci(res.get("auprc", {})),
            "f1": val("f1"), "precision": val("precision"),
            "recall": val("recall"), "specificity": val("specificity"),
            "f1_threshold": res.get("f1", {}).get("threshold", ""),
            "sens@spec0.90": val("sensitivity_at_spec_0.90"),
            "sens@spec0.95": val("sensitivity_at_spec_0.95"),
            "sens@spec0.99": val("sensitivity_at_spec_0.99"),
        }
        rows.append(row)
        print(f"{d:14s} AUROC={row['auroc']} AUPRC={row['auprc']} (trivial {row['trivial_auprc']}) "
              f"run={run_dir.name}")

    out_path = out_root / "summary_all_diseases.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
