from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))

import csv
import json
import shutil
from pathlib import Path

import torch

import run_inference

HERE = Path(__file__).resolve().parent
EVAL = HERE / "eval"
N = 20

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"

SOURCES = {
    "cfp": (_os.path.expandvars("${EYEAI_DATA}/datasets/UKB/sex/cfp/id_test.csv"), "filepath"),
    "oct": (_os.path.expandvars("${EYEAI_DATA}/datasets/UKB/sex/oct/id_test.csv"), "filepath"),
    "slo": (_os.path.expandvars("${EYEAI_DATA}/datasets/task_datasets/SLO_Glaucoma_classification/test.csv"), "image_path"),
}


def pick_images(csv_path: str, col: str, n: int) -> list[str]:
    picked = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            p = row[col]
            if Path(p).exists():
                picked.append(p)
            if len(picked) == n:
                break
    return picked


def main():
    summary = {}
    for modality, (csv_path, col) in SOURCES.items():
        img_dir = EVAL / modality
        out_dir = EVAL / "outputs" / modality
        img_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        srcs = pick_images(csv_path, col, N)
        print(f"[{modality}] {len(srcs)} images from {csv_path}")
        n_tools = None
        for src in srcs:
            dst = img_dir / Path(src).name
            if not dst.exists():
                shutil.copy(src, dst)
            result = run_inference.infer(modality, str(dst), device=DEVICE, amp=AMP)
            n_tools = result["n_tools"]
            (out_dir / f"{dst.stem}.json").write_text(json.dumps(result, indent=2))
        summary[modality] = {"n_images": len(srcs), "n_tools_per_image": n_tools}
        print(f"[{modality}] done: {len(srcs)} images x {n_tools} tools -> {out_dir}")

    print("\nSUMMARY")
    for m, s in summary.items():
        print(f"  {m}: {s['n_images']} images, {s['n_tools_per_image']} tools each")
    (EVAL / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
