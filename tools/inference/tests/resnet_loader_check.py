import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from resnet.rnflt_loader import load_rnflt

def test_load_raw_npy_keeps_sentinels():
    arr = np.full((200, 200), 50.0, np.float32)
    arr[0, 0] = -2.0; arr[0, 1] = -1.0
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.npy"); np.save(p, arr)
        x = load_rnflt(p, img_size=200)
    assert x.shape == (1, 1, 200, 200)
    assert x.dtype == torch.float32
    assert float(x[0, 0, 0, 0]) == -2.0
    assert float(x[0, 0, 0, 1]) == -1.0
    assert float(x[0, 0, 100, 100]) == 50.0

def test_load_accepts_ndarray():
    arr = np.full((200, 200), 12.0, np.float32)
    x = load_rnflt(arr, img_size=200)
    assert x.shape == (1, 1, 200, 200) and float(x[0, 0, 5, 5]) == 12.0

if __name__ == "__main__":
    test_load_raw_npy_keeps_sentinels(); test_load_accepts_ndarray(); print("ALL PASS")
