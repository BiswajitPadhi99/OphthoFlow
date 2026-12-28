#!/usr/bin/env python
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))
import csv
import os
import shutil

import numpy as np
from PIL import Image

ROOT = _os.path.expandvars("${EYEAI_DATA}/scratch/Harvard_Fairvision/OCT_SLO")
AB_SRC = os.path.join(ROOT, "SLO_OCT_AB")
AB_DST = os.path.join(ROOT, "AB_combined")
SLO = os.path.join(ROOT, "SLO")
OCT = os.path.join(ROOT, "OCT")
MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "splits", "split_manifest.csv")

SPLIT_MAP = {
    "train":   ("train", "train", "train"),
    "val":     ("train", "val",   "train"),
    "id_test": ("test",  "test",  "val"),
}


def read_manifest():
    with open(MANIFEST, newline="") as fh:
        return list(csv.DictReader(fh))


def build():
    rows = read_manifest()
    counts = {}
    for split, (src_sub, dst_sub, _) in SPLIT_MAP.items():
        dst = os.path.join(AB_DST, dst_sub)
        if os.path.islink(dst) or os.path.exists(dst):
            shutil.rmtree(dst, ignore_errors=True) if os.path.isdir(dst) else os.remove(dst)
        os.makedirs(dst, exist_ok=True)
        names = [r["filename"] for r in rows if r["split"] == split]
        n = 0
        for fn in names:
            src = os.path.join(AB_SRC, src_sub, fn)
            if not os.path.exists(src):
                raise FileNotFoundError(f"missing pre-combined AB image: {src}")
            os.symlink(src, os.path.join(dst, fn))
            n += 1
        counts[dst_sub] = n
        print(f"{dst_sub:6s}: {n} symlinks  (from {AB_SRC}/{src_sub})")
    assert counts == {"train": 15000, "val": 3000, "test": 3000}, counts
    return rows


def verify(rows, n_per_split=3):
    import random
    rng = random.Random(0)
    ok = True
    for split, (_, dst_sub, half_split) in SPLIT_MAP.items():
        names = [r["filename"] for r in rows if r["split"] == split]
        for fn in rng.sample(names, n_per_split):
            ab = np.array(Image.open(os.path.join(AB_DST, dst_sub, fn)))
            h, w = ab.shape[:2]
            left, right = ab[:, : w // 2], ab[:, w // 2:]
            slo = np.array(Image.open(os.path.join(SLO, half_split, fn)))
            oct_ = np.array(Image.open(os.path.join(OCT, half_split, fn)))
            l_is_slo = np.array_equal(left, slo)
            r_is_oct = np.array_equal(right, oct_)
            ok &= l_is_slo and r_is_oct
            print(f"  [{dst_sub}] {fn}  AB={ab.shape}  left==SLO:{l_is_slo}  right==OCT:{r_is_oct}")
    print("INTEGRITY:", "PASS (A=SLO left, B=OCT right)" if ok else "FAIL")
    assert ok


if __name__ == "__main__":
    rows = build()
    print("--- integrity check (left=SLO / right=OCT vs source halves) ---")
    verify(rows)
