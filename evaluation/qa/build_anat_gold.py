from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))

import csv
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(_os.path.expandvars("${EYEAI_ROOT}"))
TOOL_INFERENCE = REPO / "tools/inference"
RETSAM_EVAL = REPO / "tools/training/retsam_evaluation"
SEG_DATA = REPO / "datasets/segmentation_datasets"
_ROOT = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--root=")), "ID")
OUT_DIR = Path(__file__).resolve().parent / _ROOT / "anat_gold"

for p in (str(TOOL_INFERENCE), str(RETSAM_EVAL)):
    if p not in sys.path:
        sys.path.insert(0, p)

from seg.derive import derive_cup_disc, derive_lesion, derive_vessel
from seg.fov import detect_fov

CORPORA = {
    "chaksu":         ("dataloader.chaksu", "ChaksuDataset", "chaksu/samples.csv", "od_oc", None),
    "g1020":          ("dataloader.g1020", "G1020Dataset", "g1020/samples.csv", "od_oc", None),
    "origa":          ("dataloader.origa", "OrigaDataset", "origa/samples.csv", "od_oc", None),
    "fairdomain_slo": ("dataloader.fairdomain_slo", "FairDomainSLODataset",
                       "FairDomain_SLO/samples.csv", "od_oc", "test"),
    "hei_med":        ("dataloader.hei_med", "HeiMedDataset", "hei_med/samples.csv", "lesion", None),
    "e_ophtha_ex":    ("dataloader.e_ophtha", "EOphthaDataset", "e_ophtha/samples_ex.csv", "lesion", None),
    "drive":          ("dataloader.drive", "DriveDataset", "drive/samples.csv", "vessel", None),
    "fives":          ("dataloader.fives", "FivesDataset", "fives/samples.csv", "vessel", None),
    "hrf":            ("dataloader.hrf", "HrfDataset", "hrf/samples.csv", "vessel", None),
}

QUADRANTS = ["superior_left", "superior_right", "inferior_left", "inferior_right"]


def _load_dataset(corpus):
    mod_name, cls_name, csv_rel, task, split = CORPORA[corpus]
    mod = __import__(mod_name, fromlist=[cls_name])
    cls = getattr(mod, cls_name)
    ds = cls(str(SEG_DATA / csv_rel))
    if split is not None:
        ds.df = ds.df[ds.df["split"].astype(str) == split].reset_index(drop=True)
    return ds, task, split


def _row_od_oc(d):
    m, s, p = d["metrics"], d["sanity"], d["provenance"]
    return {
        "vertical_cdr": m["vertical_cdr"], "area_cdr": m["area_cdr"],
        "cup_offset_direction": m["cup_offset_direction"],
        "cup_offset_magnitude": m["cup_offset_magnitude"],
        "disc_found": s["disc_found"], "cup_found": s["cup_found"],
        "single_disc_component": s["single_disc_component"],
        "cup_within_disc": s["cup_within_disc"],
        "disc_area_px": p["disc_area_px"], "cup_area_px": p["cup_area_px"],
    }


def _row_lesion(d):
    ex = d["metrics"]["exudate"]
    return {
        "exudate_present": ex["present"],
        "exudate_area_pct_fov": ex["area_pct_fov"],
        "exudate_count_band": ex["count_band"],
        "exudate_regions_involved": "|".join(ex["regions_involved"]),
        "fov_detected": d["sanity"]["fov_detected"],
        "annotated_classes": "exudate",
    }


def _row_vessel(d):
    m = d["metrics"]
    row = {"vessel_density_fov": m["vessel_density_fov"]}
    for q in QUADRANTS:
        row[f"vessel_density_{q}"] = m["vessel_density_by_quadrant"][q]
    row["vessel_found"] = d["sanity"]["vessel_found"]
    row["fov_detected"] = d["sanity"]["fov_detected"]
    return row


def build(corpus: str) -> None:
    ds, task, split_filter = _load_dataset(corpus)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{corpus}.csv"

    rows, skipped, t0 = [], 0, time.time()
    for i in range(len(ds)):
        try:
            sample = ds[i]
        except Exception as e:
            skipped += 1
            print(f"  [skip] idx={i}: {e!r}", flush=True)
            continue

        meta = sample["metadata"]
        mask = sample["mask"].numpy().astype(np.uint8)
        rgb = sample["image_original"]

        if task == "od_oc":
            derived = _row_od_oc(derive_cup_disc(mask))
        elif task == "vessel":
            derived = _row_vessel(derive_vessel(mask, detect_fov(rgb)))
        else:
            derived = _row_lesion(derive_lesion((mask > 0).astype(np.uint8) * 2, detect_fov(rgb)))

        row = {"image_id": sample["image_id"],
               "image_path": str(ds.df.iloc[i]["image_path"]),
               "mask_path": str(ds.df.iloc[i]["mask_path"]),
               "split": meta.get("split", ""), **derived}
        rows.append(row)

        if (i + 1) % 100 == 0:
            print(f"  {corpus}: {i + 1}/{len(ds)} ({time.time() - t0:.0f}s)", flush=True)

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[done] {corpus}: {len(rows)} rows -> {out_path} "
          f"(skipped {skipped}, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    targets = [a for a in sys.argv[1:] if not a.startswith("--")] or list(CORPORA)
    for c in targets:
        if c not in CORPORA:
            raise SystemExit(f"unknown corpus {c!r}; known: {list(CORPORA)}")
    for c in targets:
        print(f"=== {c} ===", flush=True)
        build(c)
