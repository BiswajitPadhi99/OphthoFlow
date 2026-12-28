#!/usr/bin/env python
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))
import csv
import os
import shutil

import numpy as np
from PIL import Image

ROOT = _os.path.expandvars("${EYEAI_DATA}/scratch/ukbiobank/CFP_OCT")
AB_SRC = os.path.join(ROOT, "CFP_OCT_AB")
AB_DST = os.path.join(ROOT, "AB_combined")
CFP = os.path.join(ROOT, "CFP")
OCT = os.path.join(ROOT, "OCT")
MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "splits", "split_manifest.csv")

SPLIT_MAP = {
    "train":   ("train", "train", "train"),
    "val":     ("train", "val",   "train"),
    "id_test": ("test",  "test",  "val"),
}
EXPECTED = {"train": 132518, "val": 6961, "test": 34864}


def read_manifest():
    with open(MANIFEST, newline="") as fh:
        return list(csv.DictReader(fh))


def build():
    rows = read_manifest()
    counts = {}
    for split, (src_sub, dst_sub, _) in SPLIT_MAP.items():
        dst = os.path.join(AB_DST, dst_sub)
        if os.path.isdir(dst):
            shutil.rmtree(dst, ignore_errors=True)
        elif os.path.exists(dst) or os.path.islink(dst):
            os.remove(dst)
        os.makedirs(dst, exist_ok=True)
        names = [r["pair_id"] + ".png" for r in rows if r["split"] == split]
        n = 0
        for fn in names:
            src = os.path.join(AB_SRC, src_sub, fn)
            if not os.path.exists(src):
                raise FileNotFoundError(f"missing pre-combined AB image: {src}")
            os.symlink(src, os.path.join(dst, fn))
            n += 1
        counts[dst_sub] = n
        print(f"{dst_sub:6s}: {n} symlinks  (from {AB_SRC}/{src_sub})")
    assert counts == EXPECTED, f"{counts} != {EXPECTED}"
    return rows


def verify(rows, n_per_split=3):
    import random
    rng = random.Random(0)
    ok = True
    for split, (_, dst_sub, half_split) in SPLIT_MAP.items():
        names = [r["pair_id"] + ".png" for r in rows if r["split"] == split]
        for fn in rng.sample(names, n_per_split):
            ab = np.array(Image.open(os.path.join(AB_DST, dst_sub, fn)).convert("RGB"))
            h, w = ab.shape[:2]
            left, right = ab[:, : w // 2], ab[:, w // 2:]
            cfp = np.array(Image.open(os.path.join(CFP, half_split, fn)).convert("RGB"))
            oct_ = np.array(Image.open(os.path.join(OCT, half_split, fn)).convert("RGB"))
            l_is_cfp = left.shape == cfp.shape and np.array_equal(left, cfp)
            r_is_oct = right.shape == oct_.shape and np.array_equal(right, oct_)
            ok &= l_is_cfp and r_is_oct
            print(f"  [{dst_sub}] {fn}  AB={ab.shape}  left==CFP:{l_is_cfp}  right==OCT:{r_is_oct}")
    print("INTEGRITY:", "PASS (A=CFP left, B=OCT right)" if ok else "FAIL")
    assert ok


if __name__ == "__main__":
    rows = build()
    print("--- integrity check (left=CFP / right=OCT vs source halves) ---")
    verify(rows)
