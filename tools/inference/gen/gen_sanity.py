from __future__ import annotations

import numpy as np


def degenerate_sanity(g: np.ndarray) -> dict:
    arr = np.asarray(g, dtype=np.float64)
    finite = bool(np.isfinite(arr).all())
    non_constant = bool(finite and float(arr.std()) > 1e-6)
    not_blank = bool(non_constant and float(np.abs(arr).max()) > 1e-6)
    return {"ok": finite and not_blank and non_constant,
            "finite": finite, "not_blank": not_blank, "non_constant": non_constant}
