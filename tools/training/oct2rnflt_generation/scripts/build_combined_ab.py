#!/usr/bin/env python
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))
import csv
import os
import shutil

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
MANIFEST = os.path.join(PROJ, "splits", "split_manifest.csv")

EXTRACT_ROOT = _os.path.expandvars("${EYEAI_DATA}/scratch/Harvard_GF")
AB_DST = _os.path.expandvars("${EYEAI_DATA}/scratch/Harvard_GF/AB_combined")

SPLIT_MAP = {
    "train":   ("Training",   "train"),
    "val":     ("Validation", "val"),
    "id_test": ("Test",       "test"),
}
EXPECTED = {"train": 2100, "val": 300, "id_test": 900}


def read_manifest():
    with open(MANIFEST, newline="") as fh:
        return list(csv.DictReader(fh))


def load_oct_rgb(path):
    a = np.array(Image.open(path).convert("L"))
    return np.repeat(a[:, :, None], 3, axis=2)


def load_rnflt_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def build():
    rows = read_manifest()
    counts = {}
    for split, (ext_sub, dst_sub) in SPLIT_MAP.items():
        dst = os.path.join(AB_DST, dst_sub)
        if os.path.islink(dst) or os.path.exists(dst):
            shutil.rmtree(dst, ignore_errors=True) if os.path.isdir(dst) else os.remove(dst)
        os.makedirs(dst, exist_ok=True)
        names = [r["filename"] for r in rows if r["split"] == split]
        n = 0
        for fn in names:
            oct_p = os.path.join(EXTRACT_ROOT, "OCT", ext_sub, fn)
            rnf_p = os.path.join(EXTRACT_ROOT, "RNFLT", ext_sub, fn)
            if not os.path.exists(oct_p):
                raise FileNotFoundError(f"missing OCT png: {oct_p}")
            if not os.path.exists(rnf_p):
                raise FileNotFoundError(f"missing RNFLT png: {rnf_p}")
            a = load_oct_rgb(oct_p)
            b = load_rnflt_rgb(rnf_p)
            if a.shape != b.shape:
                raise ValueError(f"shape mismatch {fn}: OCT {a.shape} vs RNFLT {b.shape}")
            ab = np.concatenate([a, b], axis=1)
            Image.fromarray(ab, mode="RGB").save(os.path.join(dst, fn))
            n += 1
        counts[dst_sub] = n
        print(f"{dst_sub:6s}: {n} AB images  (OCT|RNFLT from {ext_sub})")
    assert counts == {"train": 2100, "val": 300, "test": 900}, counts
    return rows


def verify(rows, n_per_split=3):
    import random
    rng = random.Random(0)
    ok = True
    for split, (ext_sub, dst_sub) in SPLIT_MAP.items():
        names = [r["filename"] for r in rows if r["split"] == split]
        for fn in rng.sample(names, n_per_split):
            ab = np.array(Image.open(os.path.join(AB_DST, dst_sub, fn)))
            h, w = ab.shape[:2]
            left, right = ab[:, : w // 2], ab[:, w // 2:]
            oct_ = load_oct_rgb(os.path.join(EXTRACT_ROOT, "OCT", ext_sub, fn))
            rnf_ = load_rnflt_rgb(os.path.join(EXTRACT_ROOT, "RNFLT", ext_sub, fn))
            l_is_oct = np.array_equal(left, oct_)
            r_is_rnf = np.array_equal(right, rnf_)
            ok &= l_is_oct and r_is_rnf
            print(f"  [{dst_sub}] {fn}  AB={ab.shape}  left==OCT:{l_is_oct}  right==RNFLT:{r_is_rnf}")
    print("INTEGRITY:", "PASS (A=OCT left, B=RNFLT right)" if ok else "FAIL")
    assert ok


if __name__ == "__main__":
    rows = build()
    print("--- integrity check (left=OCT / right=RNFLT vs source PNGs) ---")
    verify(rows)
